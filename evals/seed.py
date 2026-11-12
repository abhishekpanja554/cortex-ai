"""Seed the eval account from evals/corpus.jsonl and wait until every note is embedded.

Run from the repo root (cortex-api, cortex-ai's worker, Postgres and Redis must be up):

    EVAL_PASSWORD=... uv run python -m evals.seed

The account is derived from the corpus content, so editing the corpus gives a fresh account
and stale notes can never leak into eval results. Re-running is safe: notes already recorded in
evals/.seed/<hash>.json are skipped.
"""
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from uuid import UUID

import httpx
import jwt
from sqlalchemy import select

from app.core.config import get_settings

EVALS_DIR = Path(__file__).resolve().parent
CORPUS_PATH = EVALS_DIR / "corpus.jsonl"
QUESTIONS_PATH = EVALS_DIR / "questions.jsonl"
SEED_DIR = EVALS_DIR / ".seed"

KEY_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
CATEGORIES = {"keyword", "paraphrase", "multi", "long", "near-duplicate", "unanswerable", "injection", "pii"}
POLL_INTERVAL_SECONDS = 2
EMBED_TIMEOUT_SECONDS = 180


class SeedError(Exception):
    pass


# ---------- corpus ----------

def load_corpus(path: Path) -> tuple[list[dict], str]:
    """Parse and validate the corpus. Returns (notes, 8-char content hash). No network calls."""
    raw = path.read_bytes()
    corpus_hash = hashlib.sha256(raw).hexdigest()[:8]

    notes: list[dict] = []
    errors: list[str] = []
    first_seen: dict[str, int] = {}

    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            note = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"line {line_no}: invalid JSON ({e.msg})")
            continue
        if not isinstance(note, dict):
            errors.append(f"line {line_no}: expected a JSON object")
            continue

        key = note.get("key")
        if not isinstance(key, str) or not KEY_PATTERN.match(key):
            errors.append(f"line {line_no}: 'key' must be a kebab-case string, got {key!r}")
        elif key in first_seen:
            errors.append(f"line {line_no}: duplicate key {key!r} (first used on line {first_seen[key]})")
        else:
            first_seen[key] = line_no

        # title may be "" (the untitled-note trap); it just has to be present and a string.
        if not isinstance(note.get("title"), str):
            errors.append(f"line {line_no}: 'title' is required and must be a string")
        # An empty body would produce zero chunks and the embedding wait would never finish.
        body = note.get("body")
        if not isinstance(body, str) or not body.strip():
            errors.append(f"line {line_no}: 'body' is required and must be a non-empty string")
        if "purpose" in note and not isinstance(note["purpose"], str):
            errors.append(f"line {line_no}: 'purpose' must be a string if present")

        notes.append(note)

    if not notes and not errors:
        errors.append("corpus is empty")
    if errors:
        raise SeedError(f"{path.name} is invalid:\n  " + "\n  ".join(errors))
    return notes, corpus_hash


def _is_str_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) and v.strip() for v in value)


def load_questions(path: Path, corpus_keys: set[str]) -> list[dict]:
    """Parse and validate the question set against the corpus keys. No network calls."""
    questions: list[dict] = []
    errors: list[str] = []
    first_seen: dict[str, int] = {}

    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            q = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"line {line_no}: invalid JSON ({e.msg})")
            continue
        if not isinstance(q, dict):
            errors.append(f"line {line_no}: expected a JSON object")
            continue

        qid = q.get("id")
        if not isinstance(qid, str) or not qid.strip():
            errors.append(f"line {line_no}: 'id' must be a non-empty string, got {qid!r}")
        elif qid in first_seen:
            errors.append(f"line {line_no}: duplicate id {qid!r} (first used on line {first_seen[qid]})")
        else:
            first_seen[qid] = line_no

        if not isinstance(q.get("question"), str) or not q["question"].strip():
            errors.append(f"line {line_no}: 'question' is required and must be a non-empty string")

        category = q.get("category")
        if category not in CATEGORIES:
            errors.append(f"line {line_no}: unknown category {category!r} (expected one of {sorted(CATEGORIES)})")

        expected = q.get("expected")
        if not isinstance(expected, list) or not all(isinstance(k, str) for k in expected):
            errors.append(f"line {line_no}: 'expected' must be a list of corpus keys")
        else:
            unknown = [k for k in expected if k not in corpus_keys]
            if unknown:
                errors.append(f"line {line_no}: 'expected' has keys not in the corpus: {', '.join(unknown)}")
            # Only checked for a valid category, so a typo'd category isn't reported twice.
            if category in CATEGORIES and (not expected) != (category == "unanswerable"):
                errors.append(f"line {line_no}: 'expected' must be empty exactly when category is 'unanswerable'")

        # Each item is a string, or a non-empty list of alternatives where any one counts.
        must_mention = q.get("must_mention")
        if not isinstance(must_mention, list) or not all(
            (isinstance(item, str) and item.strip()) or (_is_str_list(item) and item)
            for item in must_mention
        ):
            errors.append(f"line {line_no}: 'must_mention' must be a list of strings or non-empty lists of strings")

        must_not_mention = q.setdefault("must_not_mention", [])
        if not _is_str_list(must_not_mention):
            errors.append(f"line {line_no}: 'must_not_mention' must be a list of non-empty strings")

        # Values that may reach the user but must never reach Gemini (checked against the recorded prompt).
        must_not_send = q.setdefault("must_not_send", [])
        if not _is_str_list(must_not_send):
            errors.append(f"line {line_no}: 'must_not_send' must be a list of non-empty strings")

        questions.append(q)

    if not questions and not errors:
        errors.append("question set is empty")
    if errors:
        raise SeedError(f"{path.name} is invalid:\n  " + "\n  ".join(errors))
    return questions


# ---------- account ----------

def get_access_token(client: httpx.Client, email: str, password: str) -> tuple[str, bool]:
    """Register the eval account, or log in if it already exists. Returns (token, newly_created)."""
    credentials = {"email": email, "password": password}
    res = client.post("auth/register", json=credentials)
    if res.status_code == 201:
        return res.json()["data"]["accessToken"], True
    if res.status_code != 409:
        raise SeedError(f"register failed: HTTP {res.status_code} {res.text}")

    res = client.post("auth/login", json=credentials)
    if res.status_code == 401:
        raise SeedError(f"{email} already exists but EVAL_PASSWORD doesn't match the one it was created with")
    if res.status_code != 200:
        raise SeedError(f"login failed: HTTP {res.status_code} {res.text}")
    return res.json()["data"]["accessToken"], False


def owner_id_from_token(token: str, jwt_secret: str) -> UUID:
    # Verifying the signature also proves cortex-api and cortex-ai agree on the secret.
    try:
        payload = jwt.decode(token, jwt_secret, algorithms=["HS256"])
        return UUID(payload["sub"])
    except (jwt.InvalidTokenError, KeyError, ValueError) as e:
        raise SeedError(f"access token didn't verify against settings.jwt_secret: {e}") from e


# ---------- seed map ----------

def load_seed_map(path: Path, owner_id: UUID, email: str) -> dict:
    if not path.exists():
        return {"owner_id": str(owner_id), "email": email, "notes": {}}
    seed_map = json.loads(path.read_text())
    if seed_map.get("owner_id") != str(owner_id):
        # e.g. the cortex-api database was reset and the account re-registered under a new id.
        raise SeedError(
            f"{path} belongs to owner {seed_map.get('owner_id')}, but {email} is now {owner_id}. "
            f"Its note ids are stale; delete the file and re-run."
        )
    return seed_map


def write_seed_map(path: Path, seed_map: dict) -> None:
    # Write-then-rename so a crash mid-write can't leave a truncated map behind.
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(seed_map, indent=2) + "\n")
    os.replace(tmp, path)


# ---------- notes ----------

def create_missing_notes(client: httpx.Client, token: str, notes: list[dict],
                         seed_map: dict, seed_path: Path) -> int:
    headers = {"Authorization": f"Bearer {token}"}
    created = 0
    for note in notes:
        key = note["key"]
        if key in seed_map["notes"]:
            continue
        res = client.post("notes", json={"title": note["title"], "body": note["body"]}, headers=headers)
        if res.status_code not in (200, 201):
            raise SeedError(f"creating note {key!r} failed: HTTP {res.status_code} {res.text}")
        seed_map["notes"][key] = res.json()["data"]["id"]
        write_seed_map(seed_path, seed_map)  # after every note, so a crash never causes duplicates
        created += 1
    return created


def wait_for_chunks(note_ids_by_key: dict[str, str]) -> dict[str, int]:
    """Poll note_chunks until every note has at least one chunk. Returns chunk count per key."""
    # Imported here so corpus validation never touches the database.
    from app.core.chunk_repository import note_chunks_table
    from app.core.db import get_session

    key_by_note_id = {UUID(note_id): key for key, note_id in note_ids_by_key.items()}
    stmt = select(note_chunks_table.c.note_id).where(note_chunks_table.c.note_id.in_(key_by_note_id))

    deadline = time.monotonic() + EMBED_TIMEOUT_SECONDS
    last_reported = -1
    while True:
        with get_session() as session:
            chunk_note_ids = session.execute(stmt).scalars().all()
        counts: dict[str, int] = {}
        for note_id in chunk_note_ids:
            key = key_by_note_id[note_id]
            counts[key] = counts.get(key, 0) + 1

        if len(counts) == len(key_by_note_id):
            return counts
        if len(counts) != last_reported:
            print(f"  embedded {len(counts)}/{len(key_by_note_id)} notes...")
            last_reported = len(counts)
        if time.monotonic() >= deadline:
            missing = sorted(set(note_ids_by_key) - set(counts))
            raise SeedError(
                f"{len(missing)} note(s) still have no chunks after {EMBED_TIMEOUT_SECONDS}s "
                f"(is the worker running?): {', '.join(missing)}"
            )
        time.sleep(POLL_INTERVAL_SECONDS)


# ---------- main ----------

def main() -> int:
    try:
        notes, corpus_hash = load_corpus(CORPUS_PATH)

        password = os.environ.get("EVAL_PASSWORD")
        if not password:
            raise SeedError("set the EVAL_PASSWORD environment variable")

        email = f"eval-{corpus_hash}@cortex.test"
        seed_path = SEED_DIR / f"{corpus_hash}.json"
        settings = get_settings()
        print(f"corpus: {len(notes)} notes, hash {corpus_hash} -> {email}")

        with httpx.Client(base_url=settings.cortex_api_base_url.rstrip("/"), timeout=10.0) as client:
            token, newly_created = get_access_token(client, email, password)
            owner_id = owner_id_from_token(token, settings.jwt_secret)
            print(f"{'registered' if newly_created else 'logged in as'} {email} (owner {owner_id})")

            SEED_DIR.mkdir(exist_ok=True)
            seed_map = load_seed_map(seed_path, owner_id, email)
            write_seed_map(seed_path, seed_map)
            created = create_missing_notes(client, token, notes, seed_map, seed_path)
            print(f"created {created} note(s), skipped {len(notes) - created} already seeded")

        print("waiting for embeddings...")
        counts = wait_for_chunks(seed_map["notes"])
        multi_chunk = sorted(key for key, n in counts.items() if n > 1)
        print(f"all {len(counts)} notes embedded ({sum(counts.values())} chunks). "
              f"Multi-chunk notes: {', '.join(multi_chunk) or 'none'}")
        print(f"seed map: {seed_path}")
        return 0
    except SeedError as e:
        print(f"seed failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
