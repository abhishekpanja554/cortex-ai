from uuid import UUID

from app.core.chunk_repository import get_chunk_texts_for_notes, search_chunks
from app.core.cortex_api_client import CortexApiClient
from app.core.embeddings import GeminiEmbeddingClient

_RRF_K = 60

def hybrid_search(
        owner_id: UUID,
        query: str,
        top_k: int,
        embedding_client: GeminiEmbeddingClient,
        cortex_api_client: CortexApiClient,
        candidate_limit: int = 20
) -> list[dict]:
    query_embedding = embedding_client.embed_query(query)
    vector_ranks, keyword_ranks = rank_candidates(
        owner_id, query, query_embedding,
        cortex_api_client, candidate_limit
    )
    return [{k: v for k, v in r.items() if k != "chunks"}
            for r in fuse_rankings(vector_ranks, keyword_ranks, top_k)]

def rank_candidates(
        owner_id: UUID,
        query: str,
        query_embedding: list[float],
        cortex_api_client: CortexApiClient,
        candidate_limit: int
) -> tuple[dict[UUID, tuple[int, float, str, str | None, list[str]]], dict[UUID, tuple[int, str]]]:
    search_res = search_chunks(owner_id, query_embedding, candidate_limit)
    vector_ranks = _rank_vector_results(search_res)
    cortex_api_search_res = cortex_api_client.search_notes(owner_id, query, candidate_limit)
    keyword_ranks = _rank_keyword_results(cortex_api_search_res)
    return vector_ranks, keyword_ranks

def hydrate_all_chunks(owner_id: UUID, fused_results: list[dict]) -> list[dict]:
    """Give every candidate all of its note's chunks, so the reranker can find the answer chunk.

    Vector hits only carry the chunks that made the vector top-N. A note that keyword search found
    through a chunk the vector search missed would otherwise be judged on its other chunks.
    Keyword-only notes with no chunks yet (not embedded) are dropped.
    """
    chunks_by_note = get_chunk_texts_for_notes(owner_id, [res["note_id"] for res in fused_results])
    final_res = []
    for res in fused_results:
        # Fall back to the vector chunks if the note's rows vanished between the two queries.
        chunks = chunks_by_note.get(res["note_id"]) or res.get("chunks")
        if not chunks:
            continue
        res["chunks"] = chunks
        if res.get("chunk_text") is None:
            res["chunk_text"] = chunks[0]
        final_res.append(res)
    return final_res

def _rank_vector_results(chunk_results: list[dict]) -> dict[UUID, tuple[int, float, str, str | None, list[str]]]:
    chunks_by_note: dict[UUID, list[dict]] = {}
    for chunk in sorted(chunk_results, key=lambda c: c["distance"]):
        chunks_by_note.setdefault(chunk["note_id"], []).append(chunk)

    final_ranked_results = {}
    for rank, (note_id, hits) in enumerate(chunks_by_note.items(), start=1):
        best = hits[0]
        final_ranked_results[note_id] = (
            rank, best["distance"], best["chunk_text"], best.get("title"), [h["chunk_text"] for h in hits]
        )

    return final_ranked_results

def _rank_keyword_results(note_results: list[dict]) -> dict[UUID, tuple[int, str]]:
    final_ranked_results = {}
    for rank, note in enumerate(note_results, start=1):
        note_id = UUID(note["id"])
        title = note["title"]
        final_ranked_results[note_id] = (rank, title)
    return final_ranked_results

def fuse_rankings(
        vector_ranks: dict[UUID, tuple[int, float, str, str | None, list[str]]],
        keyword_ranks: dict[UUID, tuple[int, str]],
        top_k: int,
) -> list[dict]:
    all_note_ids = set(vector_ranks.keys()) | set(keyword_ranks.keys())
    fused_results = []
    for note_id in all_note_ids:
        score = 0.0
        distance = None
        chunk_text = None
        chunks = None
        vector_title = None
        keyword_title = None

        v_data = vector_ranks.get(note_id)
        k_data = keyword_ranks.get(note_id)

        if v_data is not None:
            v_rank, distance, chunk_text, vector_title, chunks = v_data
            score += 1.0 / (_RRF_K + v_rank)

        if k_data is not None:
            k_rank, keyword_title = k_data
            score += 1.0 / (_RRF_K + k_rank)
        fused_results.append({
            "note_id": note_id,
            "score": score,
            "distance": distance,
            "chunk_text": chunk_text,
            "chunks": chunks,
            # cortex-api's title is the live source of truth; the chunk's copy is
            # only as fresh as the last embedding job.
            "title": keyword_title or vector_title
        })
    fused_results.sort(key=lambda x: x["score"], reverse=True)

    return fused_results[:top_k]
