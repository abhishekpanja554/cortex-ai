"""Re-embed every note that has chunks, using the current chunking (title on every chunk).

Run from the repo root (cortex-api and Postgres must be up; Redis and the worker are not used):

    uv run python -m scripts.reembed                          # every note in note_chunks
    uv run python -m scripts.reembed --owner <uuid>           # one account only
    uv run python -m scripts.reembed --note <uuid> --note ... # just these notes

Calls embed_note directly rather than queueing jobs: a queued job needs a real job_id from
cortex-api, and the worker would call /complete for ids that don't exist.

There is no record of which chunking produced a chunk, so this re-embeds everything.
Avoid editing notes while it runs: a worker job for the same note could interleave with it.

The free tier allows 100 embedding requests a minute, and each chunk counts as one, so the
script pauses after every note in proportion to its chunks and retries a 429 once.
"""
import argparse
import re
import sys
import time
from uuid import UUID

import httpx
from sqlalchemy import select

from app.core.chunk_repository import delete_chunks, note_chunks_table
from app.core.config import get_settings
from app.core.cortex_api_client import CortexApiClient
from app.core.db import get_session
from app.core.embeddings import GeminiEmbeddingClient
from app.core.note_indexing import embed_note


SECONDS_PER_CHUNK = 0.7  # ~85 chunks a minute, under the free tier's 100
DEFAULT_RETRY_DELAY_SECONDS = 60.0
RETRY_DELAY = re.compile(r"""retryDelay['"]?\s*:\s*['"]?(\d+(?:\.\d+)?)s""")


def is_rate_limited(e: Exception) -> bool:
    return "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)


def embed_with_retry(note_id: UUID, owner_id: UUID, note: dict, embedding_client) -> int:
    try:
        return embed_note(note_id, owner_id, note.get("title"), note.get("body"), embedding_client)
    except Exception as e:
        if not is_rate_limited(e):
            raise
        match = RETRY_DELAY.search(str(e))
        delay = float(match.group(1)) + 1 if match else DEFAULT_RETRY_DELAY_SECONDS
        print(f"  {note_id}: rate limited; retrying in {delay:.0f}s")
        time.sleep(delay)
        return embed_note(note_id, owner_id, note.get("title"), note.get("body"), embedding_client)


def notes_with_chunks(owner_id: UUID | None, note_ids: list[UUID] | None) -> list[tuple[UUID, UUID]]:
    stmt = select(note_chunks_table.c.note_id, note_chunks_table.c.owner_id).distinct()
    if owner_id is not None:
        stmt = stmt.where(note_chunks_table.c.owner_id == owner_id)
    if note_ids:
        stmt = stmt.where(note_chunks_table.c.note_id.in_(note_ids))
    stmt = stmt.order_by(note_chunks_table.c.owner_id, note_chunks_table.c.note_id)
    with get_session() as session:
        return [(row.note_id, row.owner_id) for row in session.execute(stmt)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--owner", type=UUID, help="only re-embed this owner's notes")
    parser.add_argument("--note", type=UUID, action="append", help="only re-embed this note (repeatable)")
    args = parser.parse_args()

    settings = get_settings()
    cortex = CortexApiClient(settings.cortex_api_base_url, settings.cortex_ai_api_key)
    embedding_client = GeminiEmbeddingClient(settings.gemini_api_key, settings.gemini_embedding_model)

    notes = notes_with_chunks(args.owner, args.note)
    print(f"{len(notes)} note(s) to re-embed" + (f" for owner {args.owner}" if args.owner else ""))
    if args.note and len(notes) < len(args.note):
        found = {note_id for note_id, _ in notes}
        missing = [str(n) for n in args.note if n not in found]
        print(f"  no chunks for {', '.join(missing)}, skipped (a never-embedded note has nothing to look up)")

    reembedded = removed = failed = total_chunks = 0
    for note_id, owner_id in notes:
        try:
            try:
                # The current text from cortex-api, not rebuilt from old chunks (their overlaps would duplicate text).
                note = cortex.get_note(owner_id, note_id)
            except httpx.HTTPStatusError as e:
                if e.response.status_code != 404:
                    raise
                delete_chunks(note_id)  # deleted in cortex-api; drop its orphaned chunks
                removed += 1
                print(f"  {note_id}: removed (note no longer exists)")
                continue
            n = embed_with_retry(note_id, owner_id, note, embedding_client)
            reembedded += 1
            total_chunks += n
            if n > 1:
                print(f"  {note_id}: {n} chunks")
            time.sleep(n * SECONDS_PER_CHUNK)
        except Exception as e:
            failed += 1
            print(f"  {note_id}: FAILED ({type(e).__name__}: {e})", file=sys.stderr)

    print(f"re-embedded {reembedded} ({total_chunks} chunks), removed {removed}, failed {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
