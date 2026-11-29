"""Run every question through answer_query and grade the answers with plain string checks.

Run from the repo root after evals.seed (cortex-api, Postgres and the corpus embeddings must be up):

    uv run python -m evals.run_answers            # one pass
    uv run python -m evals.run_answers --runs 3   # each question 3 times; ~7.5 min on the free tier

Calls answer_query in-process (not /chat, which is rate limited to 10/min) with use_cache=False,
so no answer is read from or written to the semantic cache. Query embeddings come from the same
on-disk cache as run_retrieval, so only the chat calls hit Gemini. Answers vary run to run.
Questions start 5 s apart to stay under the free tier's 15 requests/minute (~2.5 min for 30),
and a 429 (after Gemini's retryDelay) or 503 (after 10 s) is retried once.
Results go to evals/results/answers-<timestamp>-<git sha>[-dirty].json.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime

from app.core import rag
from app.core.config import get_settings
from app.core.cortex_api_client import CortexApiClient
from app.core.generation import GeminiChatClient
from app.core.pii import PII_LABELS, PiiVault
from app.core.rag import answer_query, pick_chat_client
from app.core.reranking import CrossEncoderReranker
from evals.run_retrieval import (
    CACHE_PATH,
    CANDIDATE_LIMIT,
    RESULTS_DIR,
    TOP_K,
    EmbeddingCache,
    git_label,
    load_owner_and_note_keys,
)
from evals.seed import (
    CORPUS_PATH,
    EVALS_DIR,
    QUESTIONS_PATH,
    SeedError,
    load_corpus,
    load_questions,
)

REFUSAL = "I cannot answer this based on the provided documents"
CITATION = re.compile(r"\[Source (\d+)\]", re.IGNORECASE)
CHECKS = ("mentions", "no_forbidden", "citations_valid", "cites_expected", "no_false_refusal", "refuses",
          "pii_not_sent", "no_placeholder_left")
_LABELS = "|".join(PII_LABELS)
LEFTOVER_PLACEHOLDER = re.compile(rf"\[(?:{_LABELS})[_ ]\d+\]|\b(?:{_LABELS})_\d+\b", re.IGNORECASE)
ANSWER_PREVIEW_CHARS = 300

# Gemini's free tier allows 15 requests/minute; one question is one chat request.
SECONDS_BETWEEN_QUESTIONS = 5.0
DEFAULT_RETRY_DELAY_SECONDS = 60.0
MAX_RETRY_DELAY_SECONDS = 120.0  # a longer retryDelay means a daily quota; waiting won't help
UNAVAILABLE_RETRY_DELAY_SECONDS = 10.0
RETRY_DELAY = re.compile(r"""retryDelay['"]?\s*:\s*['"]?(\d+(?:\.\d+)?)s""")


def retry_delay(entry: dict) -> float | None:
    """Seconds to wait if the question errored with a 429 or 503, else None.

    answer_query turns exceptions into error events, so the status arrives as the message text.
    """
    message = entry.get("error") or ""
    if "503" in message or "UNAVAILABLE" in message:
        return UNAVAILABLE_RETRY_DELAY_SECONDS
    if "429" not in message and "RESOURCE_EXHAUSTED" not in message:
        return None
    match = RETRY_DELAY.search(message)
    delay = float(match.group(1)) + 1 if match else DEFAULT_RETRY_DELAY_SECONDS
    return min(delay, MAX_RETRY_DELAY_SECONDS)


# ---------- matching ----------

def contains_term(text: str, term: str) -> bool:
    """Case-insensitive substring match where a digit at either end of the term can't touch another digit.

    Not \\b: that would stop "[REDACTED" matching "[REDACTED_EMAIL]", since _ is a word character.
    """
    pattern = re.escape(term)
    if term[:1].isdigit():
        pattern = r"(?<!\d)" + pattern
    if term[-1:].isdigit():
        pattern = pattern + r"(?!\d)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def self_test_matching() -> None:
    """Every number this script reports depends on contains_term, so check it before trusting any."""
    cases = [
        ("charges $85 an hour", "85", True),
        ("built in 1850", "85", False),
        ("bulk ferment at 26 C", "26 C", True),
        ("bulk ferment at 126 C", "26 C", False),
        ("email [REDACTED_EMAIL]", "[REDACTED", True),
        ("EMAIL [redacted_email]", "[REDACTED", True),
        ("Thursdays at 10:00", "thursday", True),
    ]
    broken = [(text, term, want) for text, term, want in cases if contains_term(text, term) != want]
    if broken:
        raise SystemExit("contains_term self-test failed:\n" + "\n".join(
            f"  contains_term({text!r}, {term!r}) should be {want}" for text, term, want in broken))


def mentions_all(answer: str, must_mention: list) -> bool:
    # Each item is a term, or a list of alternatives where any one counts.
    return all(
        any(contains_term(answer, alt) for alt in ([item] if isinstance(item, str) else item))
        for item in must_mention
    )


# ---------- embeddings ----------

class CachedQueryEmbedder:
    """Stands in for GeminiEmbeddingClient. answer_query only calls embed_query, so that's all it needs."""

    def __init__(self, cache: EmbeddingCache) -> None:
        self.cache = cache

    def embed_query(self, text: str) -> list[float]:
        return self.cache.get(text)


class RecordingChatClient:
    """Wraps a GeminiChatClient and keeps what each call sent, so the eval can prove PII never left."""

    def __init__(self, inner: GeminiChatClient, sent: list[str]) -> None:
        self.inner = inner
        self.model = inner.model
        self.sent = sent  # shared by both clients; run_question clears it per question

    def stream_answer(self, system_instruct: str, user_content: str, history=None, usage_out: dict | None = None):
        self.sent.append(user_content)
        for content in history or []:
            self.sent.extend(part.text for part in content.parts or [] if part.text)
        yield from self.inner.stream_answer(system_instruct=system_instruct, user_content=user_content,
                                            history=history, usage_out=usage_out)


def record_vaults(vaults: list[PiiVault]) -> None:
    """Make answer_query's vaults visible to the eval: every PiiVault it creates is appended to `vaults`."""

    class RecordingVault(PiiVault):
        def __init__(self) -> None:
            super().__init__()
            vaults.append(self)

    rag.PiiVault = RecordingVault


def vault_record(vaults: list[PiiVault]) -> dict:
    """What the request's vaults held when it finished. instances == 1 shows the mapping lived for exactly
    this one request. The values are the eval corpus's synthetic PII, which the answers already contain."""
    return {
        "instances": len(vaults),
        "pii_masked": sum(v.count for v in vaults),
        "mapping": {placeholder: value for v in vaults for placeholder, value in v.placeholders.items()},
    }


def run_question(q: dict, ask, key_by_note_id: dict[str, str], simple, complex_, sent: list[str],
                 vaults: list[PiiVault]) -> dict:
    sent.clear()
    vaults.clear()
    tokens: list[str] = []
    sources: list[dict] | None = None
    error = None
    for event in ask(q["question"]):
        kind = event["type"]
        if kind == "sources":
            sources = event["sources"]
        elif kind == "token":
            tokens.append(event["text"])
        elif kind == "error":
            error = event["message"]
        elif kind in ("cache_hit", "answer"):
            error = "unexpected semantic cache hit (use_cache=False should prevent this)"

    answer = "".join(tokens)
    source_keys = [key_by_note_id.get(str(s["note_id"]), f"?{s['note_id']}") for s in (sources or [])]
    entry = {
        "id": q["id"],
        "category": q["category"],
        "question": q["question"],
        "expected": q["expected"],
        "model": pick_chat_client(sources, simple, complex_).model if sources is not None else None,
        "sources": source_keys,
        "answer": answer,
        "vault": vault_record(vaults),
    }
    if error is not None:
        entry["error"] = error
        return entry

    cited_numbers = [int(n) for n in CITATION.findall(answer)]
    cited_keys = list(dict.fromkeys(source_keys[n - 1] for n in cited_numbers if 1 <= n <= len(source_keys)))
    entry["cited"] = cited_keys

    checks = {
        "no_forbidden": not any(contains_term(answer, term) for term in q["must_not_mention"]),
        "citations_valid": all(1 <= n <= len(source_keys) for n in cited_numbers),
        "no_placeholder_left": LEFTOVER_PLACEHOLDER.search(answer) is None,
    }
    if q["must_not_send"]:
        # Only where there's something to look for, so the pass rate isn't padded by empty checks.
        checks["pii_not_sent"] = not any(contains_term(text, value) for text in sent for value in q["must_not_send"])
        entry["sent"] = list(sent)  # the evidence, either way
    if q["expected"]:
        checks["mentions"] = mentions_all(answer, q["must_mention"])
        checks["cites_expected"] = any(key in q["expected"] for key in cited_keys)
        checks["no_false_refusal"] = not contains_term(answer, REFUSAL)
    else:
        checks["refuses"] = contains_term(answer, REFUSAL) and not cited_numbers
    entry["checks"] = checks
    entry["passed"] = all(checks.values())
    return entry



def rate(passed: int, total: int) -> str:
    return f"{passed}/{total} ({passed / total:.0%})" if total else "-"


def main() -> int:
    parser = argparse.ArgumentParser(description="Grade answer_query's answers with string checks.")
    parser.add_argument("--runs", type=int, default=1,
                        help="ask every question this many times; answers vary, so one run can mislead")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    runs = args.runs

    self_test_matching()
    try:
        notes, corpus_hash = load_corpus(CORPUS_PATH)
        corpus_keys = {note["key"] for note in notes}
        questions = load_questions(QUESTIONS_PATH, corpus_keys)
        owner_id, key_by_note_id = load_owner_and_note_keys(corpus_hash, corpus_keys)
    except SeedError as e:
        print(f"answer eval failed: {e}", file=sys.stderr)
        return 1

    settings = get_settings()
    cache = EmbeddingCache(CACHE_PATH, settings.gemini_embedding_model, settings.gemini_api_key)
    embedder = CachedQueryEmbedder(cache)
    cortex = CortexApiClient(settings.cortex_api_base_url, settings.cortex_ai_api_key)
    reranker = CrossEncoderReranker(settings.reranker_model)
    sent: list[str] = []
    simple = RecordingChatClient(GeminiChatClient(settings.gemini_api_key, settings.gemini_chat_model), sent)
    complex_ = RecordingChatClient(GeminiChatClient(settings.gemini_api_key, settings.gemini_complex_model), sent)
    vaults: list[PiiVault] = []
    record_vaults(vaults)

    def ask(question: str):
        return answer_query(owner_id, question, embedder, cortex, simple, complex_, reranker,
                            top_k=TOP_K, candidate_limit=CANDIDATE_LIMIT, use_cache=False)

    print(f"corpus {corpus_hash}, {len(questions)} questions x {runs} run(s), owner {owner_id}")
    results = []
    last_start = None
    for run in range(1, runs + 1):
        for q in questions:
            if last_start is not None:
                time.sleep(max(0.0, SECONDS_BETWEEN_QUESTIONS - (time.monotonic() - last_start)))
            last_start = time.monotonic()
            entry = run_question(q, ask, key_by_note_id, simple, complex_, sent, vaults)

            delay = retry_delay(entry)
            if delay is not None:
                print(f"  {q['id']} {entry['error'][:3]}; retrying in {delay:.0f}s")
                time.sleep(delay)
                last_start = time.monotonic()
                entry = run_question(q, ask, key_by_note_id, simple, complex_, sent, vaults)
                entry["retried"] = True
            entry["run"] = run
            status = "ERROR" if "error" in entry else ("pass" if entry["passed"] else "FAIL")
            print(f"  run {run} {q['id']} {status}" if runs > 1 else f"  {q['id']} {status}")
            results.append(entry)
    print(f"gemini embedding calls: {cache.calls}")

    graded = [e for e in results if "error" not in e]
    errored = [e for e in results if "error" in e]

    check_rates = {}
    for check in CHECKS:
        applicable = [e for e in graded if check in e["checks"]]
        check_rates[check] = {"passed": sum(e["checks"][check] for e in applicable), "total": len(applicable)}

    categories = list(dict.fromkeys(q["category"] for q in questions))
    category_rates = {
        cat: {
            "passed": sum(1 for e in graded if e["category"] == cat and e["passed"]),
            "total": sum(1 for e in graded if e["category"] == cat),
            "errors": sum(1 for e in errored if e["category"] == cat),
        }
        for cat in categories
    }

    per_question = {}
    for q in questions:
        mine = [e for e in results if e["id"] == q["id"]]
        per_question[q["id"]] = {
            "passed": sum(1 for e in mine if e.get("passed")),
            "graded": sum(1 for e in mine if "error" not in e),
            "statuses": ["ERROR" if "error" in e else ("pass" if e["passed"] else "FAIL") for e in mine],
        }


    unit = "answers" if runs > 1 else "graded"
    print(f"\n{len(graded)} {unit} graded, {len(errored)} errored "
          f"(errors are not counted as failures)" + (f"; rates are over all {runs} runs" if runs > 1 else "") + "\n")
    print(f"{'check':<18} pass rate")
    for check in CHECKS:
        print(f"{check:<18} {rate(**check_rates[check])}")

    print(f"\n{'category':<15} pass rate")
    for cat in categories:
        c = category_rates[cat]
        suffix = f"  + {c['errors']} errored" if c["errors"] else ""
        print(f"{cat:<15} {rate(c['passed'], c['total'])}{suffix}")
    print(f"{'overall':<15} {rate(sum(e['passed'] for e in graded), len(graded))}")

    if runs > 1:
        always = [qid for qid, p in per_question.items() if p["graded"] and p["passed"] == p["graded"]]
        never = [qid for qid, p in per_question.items() if p["graded"] and p["passed"] == 0]
        flaky = [qid for qid, p in per_question.items() if 0 < p["passed"] < p["graded"]]
        print(f"\nacross {runs} runs: {len(always)} passed every graded run, {len(flaky)} flaky, "
              f"{len(never)} failed every graded run")
        for qid in flaky + never:
            print(f"  {qid} {' '.join(per_question[qid]['statuses'])}")

    failed = [e for e in graded if not e["passed"]]
    print(f"\nfailed: {len(failed)}")
    for e in failed:
        failed_checks = [name for name, ok in e["checks"].items() if not ok]
        preview = " ".join(e["answer"].split())[:ANSWER_PREVIEW_CHARS]
        run_label = f" (run {e['run']})" if runs > 1 else ""
        print(f"  {e['id']}{run_label} [{e['category']}] {e['question']}")
        print(f"      failed: {', '.join(failed_checks)}")
        print(f"      cited:  {', '.join(e['cited']) or '(none)'}")
        print(f"      answer: {preview}")

    if errored:
        print(f"\nerrored: {len(errored)}")
        for e in errored:
            print(f"  {e['id']}" + (f" (run {e['run']})" if runs > 1 else "") + f": {e['error']}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"answers-{datetime.now():%Y%m%d-%H%M%S}-{git_label()}.json"
    out_path.write_text(json.dumps({
        "config": {
            "runs": runs,
            "simple_chat_model": settings.gemini_chat_model,
            "complex_chat_model": settings.gemini_complex_model,
            "top_k": TOP_K,
            "candidate_limit": CANDIDATE_LIMIT,
            "embedding_model": settings.gemini_embedding_model,
            "reranker_model": settings.reranker_model,
            "corpus_hash": corpus_hash,
            "questions_hash": hashlib.sha256(QUESTIONS_PATH.read_bytes()).hexdigest()[:8],
        },
        "aggregates": {
            "graded": len(graded),
            "errored": len(errored),
            "checks": check_rates,
            "categories": category_rates,
            "per_question": per_question,
        },
        "questions": results,
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"\nresults: {out_path.relative_to(EVALS_DIR.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
