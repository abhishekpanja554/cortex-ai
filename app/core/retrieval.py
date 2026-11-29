from dataclasses import dataclass
from uuid import UUID

from app.core.cortex_api_client import CortexApiClient
from app.core.hybrid_search import (
    fuse_rankings,
    hydrate_all_chunks,
    rank_candidates,
)
from app.core.reranking import CrossEncoderReranker


@dataclass
class Retrieval:
    vector: list[UUID]
    keyword: list[UUID]
    fused: list[dict]
    sources: list[dict]
    scored_chunks: int  # (query, chunk) pairs the cross-encoder scored: the cost of full coverage


def retrieve(
        owner_id: UUID,
        query: str,
        query_embedding: list[float],
        cortex_api_client: CortexApiClient,
        reranker: CrossEncoderReranker,
        top_k: int = 5,
        candidate_limit: int = 20
) -> Retrieval:
    vector_ranks, keyword_ranks = rank_candidates(
        owner_id, 
        query, 
        query_embedding,
        cortex_api_client, 
        candidate_limit)

    fused = hydrate_all_chunks(owner_id, fuse_rankings(vector_ranks, keyword_ranks, candidate_limit))
    sources = reranker.rerank(query, [dict(item) for item in fused], top_k=top_k)

    return Retrieval(
        vector=sorted(vector_ranks, key=lambda note_id: vector_ranks[note_id][0]),
        keyword=sorted(keyword_ranks, key=lambda note_id: keyword_ranks[note_id][0]),
        fused=fused,
        sources=sources,
        scored_chunks=sum(len(item["chunks"]) for item in fused),
    )
