"""Tests for what retrieve() hands the reranker. No services needed (the DB and cortex-api are stubbed,
and the cross-encoder is replaced by a fake that scores by a marker string):

    uv run python -m tests.test_retrieval

The settings still load from .env, because importing the chunk repository builds the (unconnected) engine.
Plain asserts, so pytest will also collect these if it's added later.
"""
import sys
from contextlib import contextmanager
from uuid import UUID, uuid4

import app.core.hybrid_search as hybrid_search
from app.core.reranking import CrossEncoderReranker
from app.core.retrieval import retrieve

OWNER = uuid4()
LOCKER = UUID("00000000-0000-0000-0000-00000000000a")   # the note with the answer
OTHER = UUID("00000000-0000-0000-0000-00000000000b")    # a distractor

ANSWER_MARKER = "31-07-19"
LOCKER_CHUNKS = [
    "Gym membership\n\nThe gym opens at 6 and the pool closes at 9.",
    "Gym membership\n\nLocker 214 combination: 31-07-19.",
]
OTHER_CHUNKS = ["Bike lock\n\nThe bike lock code is on the receipt."]
ALL_CHUNKS = {LOCKER: LOCKER_CHUNKS, OTHER: OTHER_CHUNKS}


class MarkerModel:
    """Stands in for the CrossEncoder: 1.0 for a chunk containing the marker, else 0.0."""

    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def predict(self, pairs):
        self.pairs.extend(pairs)
        return [1.0 if ANSWER_MARKER in text else 0.0 for _, text in pairs]


class RecordingReranker(CrossEncoderReranker):
    """The real rerank() logic, a fake model, and a copy of exactly what it was given."""

    def __init__(self) -> None:  # skips loading the real model
        self.model = MarkerModel()
        self.inputs: dict[UUID, list[str]] | None = None

    def rerank(self, query, candidates, top_k):
        # Copy before super(): rerank() pops "chunks" from each candidate.
        self.inputs = {c["note_id"]: list(c.get("chunks") or [c["chunk_text"]]) for c in candidates}
        return super().rerank(query, candidates, top_k)


class FakeCortexApi:
    def __init__(self, note_ids: list[UUID]) -> None:
        self.note_ids = note_ids

    def search_notes(self, owner_id, query, limit):
        return [{"id": str(n), "title": "title"} for n in self.note_ids]


def vector_hit(note_id: UUID, chunk_index: int, distance: float) -> dict:
    return {"note_id": note_id, "chunk_index": chunk_index, "chunk_text": ALL_CHUNKS[note_id][chunk_index],
            "title": "title", "distance": distance}


@contextmanager
def stubbed_db(vector_hits: list[dict], stored_chunks: dict[UUID, list[str]]):
    saved = hybrid_search.search_chunks, hybrid_search.get_chunk_texts_for_notes
    hybrid_search.search_chunks = lambda owner_id, embedding, limit: list(vector_hits)
    hybrid_search.get_chunk_texts_for_notes = lambda owner_id, note_ids: {
        n: list(stored_chunks[n]) for n in note_ids if n in stored_chunks}
    try:
        yield
    finally:
        hybrid_search.search_chunks, hybrid_search.get_chunk_texts_for_notes = saved


def run(vector_hits: list[dict], keyword_ids: list[UUID], stored_chunks=ALL_CHUNKS):
    reranker = RecordingReranker()
    with stubbed_db(vector_hits, stored_chunks):
        r = retrieve(OWNER, "locker 214 combination", [0.0], FakeCortexApi(keyword_ids), reranker, top_k=5)
    return r, reranker


# ---------- tests ----------

def test_keyword_only_note_contributes_the_final_chunk():
    """The vector search misses the locker note entirely; only the keyword path can supply the answer."""
    r, reranker = run(vector_hits=[vector_hit(OTHER, 0, 0.1)], keyword_ids=[LOCKER])
    assert LOCKER not in r.vector, r.vector
    assert r.keyword == [LOCKER], r.keyword
    assert set(reranker.inputs) == {LOCKER, OTHER}, reranker.inputs
    assert reranker.inputs[LOCKER] == LOCKER_CHUNKS, reranker.inputs[LOCKER]
    assert r.sources[0]["note_id"] == LOCKER, r.sources
    assert ANSWER_MARKER in r.sources[0]["chunk_text"], r.sources[0]["chunk_text"]
    assert r.scored_chunks == len(reranker.model.pairs) == 3, (r.scored_chunks, reranker.model.pairs)


def test_note_found_by_both_paths_is_judged_on_every_chunk():
    """Vector search finds the locker note only through its opening chunk; keyword search finds the note
    because of the answer chunk. The reranker must still get the answer chunk."""
    r, reranker = run(vector_hits=[vector_hit(LOCKER, 0, 0.1), vector_hit(OTHER, 0, 0.2)],
                      keyword_ids=[LOCKER])
    assert LOCKER in r.vector and LOCKER in r.keyword, (r.vector, r.keyword)
    assert reranker.inputs[LOCKER] == LOCKER_CHUNKS, reranker.inputs[LOCKER]
    assert r.sources[0]["note_id"] == LOCKER, r.sources
    assert ANSWER_MARKER in r.sources[0]["chunk_text"], r.sources[0]["chunk_text"]
    assert r.scored_chunks == 3, r.scored_chunks


def test_keyword_hit_not_embedded_yet_is_dropped():
    r, reranker = run(vector_hits=[vector_hit(OTHER, 0, 0.1)], keyword_ids=[LOCKER],
                      stored_chunks={OTHER: OTHER_CHUNKS})
    assert set(reranker.inputs) == {OTHER}, reranker.inputs
    assert [s["note_id"] for s in r.sources] == [OTHER], r.sources
    assert r.scored_chunks == 1, r.scored_chunks


def test_vector_hit_keeps_its_chunks_if_the_rows_vanish():
    """The note's chunks were deleted between the vector query and the chunk query."""
    r, reranker = run(vector_hits=[vector_hit(LOCKER, 1, 0.1)], keyword_ids=[], stored_chunks={})
    assert reranker.inputs == {LOCKER: [LOCKER_CHUNKS[1]]}, reranker.inputs
    assert r.scored_chunks == 1, r.scored_chunks


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok    {name}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {name}: {e}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
