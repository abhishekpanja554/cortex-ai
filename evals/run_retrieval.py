"""Score retrieval at every stage (vector, keyword, fused, reranked) against evals/questions.jsonl.

Run from the repo root after evals.seed (cortex-api, Postgres and the corpus embeddings must be up;
the worker and Redis are not needed):

    uv run python -m evals.run_retrieval

Query embeddings are cached in evals/.cache/, so only the first run (or a new question or embedding
model) calls Gemini. Results go to evals/results/retrieval-<timestamp>-<git sha>[-dirty].json.
"""
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from uuid import UUID

from app.core.config import get_settings
from app.core.cortex_api_client import CortexApiClient
from app.core.reranking import CrossEncoderReranker
from app.core.retrieval import retrieve
from evals.seed import (
    CORPUS_PATH,
    EVALS_DIR,
    QUESTIONS_PATH,
    SEED_DIR,
    SeedError,
    load_corpus,
    load_questions,
)

TOP_K = 5
CANDIDATE_LIMIT = 20
STAGES = ("vector", "keyword", "fused", "reranked")

CACHE_PATH = EVALS_DIR / ".cache" / "query_embeddings.json"
RESULTS_DIR = EVALS_DIR / "results"


def load_owner_and_note_keys(corpus_hash: str, corpus_keys: set[str]) -> tuple[UUID, dict[str, str]]:
    """Returns (owner_id, {note_id string: corpus key}) from the seed map for this corpus."""
    seed_path = SEED_DIR / f"{corpus_hash}.json"
    if not seed_path.exists():
        raise SeedError(f"no seed map for corpus {corpus_hash} at {seed_path}: run evals.seed first")
    seed_map = json.loads(seed_path.read_text())
    missing = sorted(corpus_keys - set(seed_map["notes"]))
    if missing:
        raise SeedError(f"seed map is missing {len(missing)} note(s) ({', '.join(missing)}): run evals.seed first")
    return UUID(seed_map["owner_id"]), {note_id: key for key, note_id in seed_map["notes"].items()}


class EmbeddingCache:
    """Query embeddings on disk, keyed by sha256(model + question), so reruns make no Gemini calls."""

    def __init__(self, path: Path, model: str, api_key: str) -> None:
        self.path = path
        self.model = model
        self.api_key = api_key
        self.entries: dict[str, list[float]] = json.loads(path.read_text()) if path.exists() else {}
        self.client = None  # created on first miss
        self.calls = 0

    def get(self, question: str) -> list[float]:
        cache_key = hashlib.sha256(f"{self.model}\n{question}".encode()).hexdigest()
        if cache_key not in self.entries:
            if self.client is None:
                from app.core.embeddings import GeminiEmbeddingClient
                self.client = GeminiEmbeddingClient(self.api_key, self.model)
            self.entries[cache_key] = self.client.embed_query(question)
            self.calls += 1
            self._save()
        return self.entries[cache_key]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.entries))
        os.replace(tmp, self.path)


def git_label() -> str:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain", "--",
                             "app", "evals", "scripts", "tests", "pyproject.toml", "uv.lock",
                             ":(exclude)evals/results"],
                            capture_output=True, text=True, check=True).stdout.strip()
    return f"{sha}-dirty" if status else sha

def score(expected: list[str], top: list[str]) -> dict[str, float]:
    ranks = [rank for rank, key in enumerate(top[:TOP_K], start=1) if key in expected]
    found = {key for key in top[:TOP_K] if key in expected}
    return {
        "hit1": 1.0 if ranks and ranks[0] == 1 else 0.0,
        "hit": 1.0 if ranks else 0.0,
        "mrr": 1.0 / ranks[0] if ranks else 0.0,
        "recall": len(found) / len(expected),
    }


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0

def main() -> int:
    try:
        notes, corpus_hash = load_corpus(CORPUS_PATH)
        corpus_keys = {note["key"] for note in notes}
        questions = load_questions(QUESTIONS_PATH, corpus_keys)
        owner_id, key_by_note_id = load_owner_and_note_keys(corpus_hash, corpus_keys)
    except SeedError as e:
        print(f"retrieval eval failed: {e}", file=sys.stderr)
        return 1

    settings = get_settings()
    cache = EmbeddingCache(CACHE_PATH, settings.gemini_embedding_model, settings.gemini_api_key)
    cortex = CortexApiClient(settings.cortex_api_base_url, settings.cortex_ai_api_key)
    reranker = CrossEncoderReranker(settings.reranker_model)

    def to_keys(note_ids) -> list[str]:
        return [key_by_note_id.get(str(note_id), f"?{note_id}") for note_id in note_ids][:TOP_K]

    print(f"corpus {corpus_hash}, {len(questions)} questions, owner {owner_id}")
    per_question = []
    for q in questions:
        r = retrieve(owner_id, q["question"], cache.get(q["question"]), cortex, reranker,
                     top_k=TOP_K, candidate_limit=CANDIDATE_LIMIT)
        stages = {
            "vector": to_keys(r.vector),
            "keyword": to_keys(r.keyword),
            "fused": to_keys(item["note_id"] for item in r.fused),
            "reranked": to_keys(item["note_id"] for item in r.sources),
        }
        entry = {"id": q["id"], "category": q["category"], "question": q["question"],
                 "expected": q["expected"], "stages": stages, "scored_chunks": r.scored_chunks}
        if q["expected"]:
            entry["metrics"] = {stage: score(q["expected"], stages[stage]) for stage in STAGES}
        per_question.append(entry)
    print(f"gemini embedding calls: {cache.calls}")
    chunk_counts = [e["scored_chunks"] for e in per_question]
    scored_chunks = {"mean": mean(chunk_counts), "max": max(chunk_counts, default=0), "total": sum(chunk_counts)}
    print(f"cross-encoder chunks scored per question: mean {scored_chunks['mean']}, "
          f"max {scored_chunks['max']}, total {scored_chunks['total']}")

    scored = [e for e in per_question if "metrics" in e]
    overall = {
        stage: {m: mean([e["metrics"][stage][m] for e in scored]) for m in ("hit1", "hit", "mrr", "recall")}
        for stage in STAGES
    }
    categories = sorted({e["category"] for e in scored})
    hit_by_category = {
        cat: {stage: mean([e["metrics"][stage]["hit"] for e in scored if e["category"] == cat])
              for stage in STAGES}
        for cat in categories
    }

    print(f"\n{len(scored)} answerable questions, top_k={TOP_K}, candidate_limit={CANDIDATE_LIMIT}\n")
    print(f"{'stage':<10} {'hit@1':>6} {'hit@5':>6} {'mrr@5':>6} {'recall@5':>9}")
    for stage in STAGES:
        o = overall[stage]
        print(f"{stage:<10} {o['hit1']:>6.3f} {o['hit']:>6.3f} {o['mrr']:>6.3f} {o['recall']:>9.3f}")

    print(f"\nhit@5 by category\n{'category':<15} {'n':>2} " + " ".join(f"{s:>8}" for s in STAGES))
    for cat in categories:
        n = sum(1 for e in scored if e["category"] == cat)
        print(f"{cat:<15} {n:>2} " + " ".join(f"{hit_by_category[cat][s]:>8.3f}" for s in STAGES))

    misses = [e for e in scored if e["metrics"]["reranked"]["recall"] < 1.0]
    print(f"\nreranked misses: {len(misses)}")
    for e in misses:
        missing = [k for k in e["expected"] if k not in e["stages"]["reranked"]]
        print(f"  {e['id']} [{e['category']}] {e['question']}")
        print(f"      missing {', '.join(missing)}; got {', '.join(e['stages']['reranked']) or '(nothing)'}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"retrieval-{datetime.now():%Y%m%d-%H%M%S}-{git_label()}.json"
    out_path.write_text(json.dumps({
        "config": {
            "top_k": TOP_K,
            "candidate_limit": CANDIDATE_LIMIT,
            "embedding_model": settings.gemini_embedding_model,
            "reranker_model": settings.reranker_model,
            "corpus_hash": corpus_hash,
            "questions_hash": hashlib.sha256(QUESTIONS_PATH.read_bytes()).hexdigest()[:8],
        },
        "aggregates": {
            "answerable_questions": len(scored),
            "overall": overall,
            "hit_by_category": hit_by_category,
            "scored_chunks": scored_chunks,
        },
        "questions": per_question,
    }, indent=2) + "\n")
    print(f"\nresults: {out_path.relative_to(EVALS_DIR.parent)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
