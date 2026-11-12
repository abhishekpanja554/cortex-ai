from uuid import UUID

from app.core.chunk_repository import delete_chunks, save_chunks
from app.core.chunking import chunk_note
from app.core.config import get_settings
from app.core.embeddings import GeminiEmbeddingClient


def embed_note(note_id: UUID, owner_id: UUID, title: str | None, body: str | None,
               embedding_client: GeminiEmbeddingClient) -> int:
    """Replace a note's chunks with freshly embedded ones. Returns the new chunk count.

    The worker and scripts/reembed.py both go through here, so they can never chunk differently.
    """
    settings = get_settings()
    chunks = chunk_note(title, body, settings.chunk_size_tokens, settings.chunk_overlap_tokens)
    # Embed before deleting: if Gemini fails, the old chunks stay searchable.
    embeddings = embedding_client.embed(chunks)
    delete_chunks(note_id)
    # chunk_text is stored with the title on it, exactly as embedded, so the reranker and the
    # model see the same text the vector search matched.
    save_chunks(note_id, owner_id, title=title, chunks=chunks, embeddingd=embeddings)
    return len(chunks)
