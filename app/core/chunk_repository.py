from uuid import UUID

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert

from app.core.db import get_session

metadata = sa.MetaData()
note_chunks_table = sa.Table(
    "note_chunks",
    metadata,
    sa.Column("id", sa.dialects.postgresql.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
    sa.Column("note_id", sa.dialects.postgresql.UUID(as_uuid=True), nullable=False),
    sa.Column("owner_id", sa.dialects.postgresql.UUID(as_uuid=True), nullable=False),
    sa.Column("chunk_index", sa.Integer, nullable=False),
    sa.Column("chunk_text", sa.Text, nullable=False),
    sa.Column("title", sa.Text, nullable=True),
    sa.Column("embedding", Vector(3072), nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
)

def save_chunks(note_id: UUID, owner_id: UUID, title: str | None, chunks: list[str], embeddingd: list[list[float]]) -> None:
    if len(chunks) != len(embeddingd):
        raise ValueError(f"chunks and embeddings must have the same length ({len(chunks)} != {len(embeddingd)})")

    if not chunks:
        return

    insert_values = [
        {
            "note_id": note_id,
            "owner_id": owner_id,
            "chunk_index": i,
            "chunk_text": chunk,
            "title": title or None,
            "embedding": embedding,
        }
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddingd))
    ]

    with get_session() as session:
        session.execute(insert(note_chunks_table), insert_values)
        session.commit()

def delete_chunks(note_id: UUID ) -> None:
    with get_session() as session:
        session.execute(delete(note_chunks_table).where(note_chunks_table.c.note_id == note_id))
        session.commit()

def search_chunks(owner_id: UUID, query_embedding: list[float], top_k: int) -> list[dict]:
    distance_expr = note_chunks_table.c.embedding.cosine_distance(query_embedding)

    stmt = (
        select(
            note_chunks_table.c.note_id,
            note_chunks_table.c.chunk_index,
            note_chunks_table.c.chunk_text,
            note_chunks_table.c.title,
            distance_expr.label("distance")
        ).where(note_chunks_table.c.owner_id == owner_id)
        .order_by(distance_expr)
        .limit(top_k)
    )

    with get_session() as session:
        result = session.execute(stmt)
        return [dict(row._mapping) for row in result]

def get_chunk_texts_for_notes(owner_id: UUID, note_ids: list[UUID]) -> dict[UUID, list[str]]:
    #Every chunk of each note, in chunk order. A note with no chunks (not embedded yet) is absent
    if not note_ids:
        return {}
    stmt = (
        select(note_chunks_table.c.note_id, note_chunks_table.c.chunk_text)
        .where(note_chunks_table.c.owner_id == owner_id, note_chunks_table.c.note_id.in_(note_ids))
        .order_by(note_chunks_table.c.note_id, note_chunks_table.c.chunk_index)
    )
    chunks_by_note: dict[UUID, list[str]] = {}
    with get_session() as session:
        for note_id, chunk_text in session.execute(stmt):
            chunks_by_note.setdefault(note_id, []).append(chunk_text)
    return chunks_by_note

def get_chunk_text_for_note(owner_id: UUID, note_id: UUID) -> str|None:
    stmt = (
        select(
            note_chunks_table.c.chunk_text
        ).where(
            note_chunks_table.c.owner_id == owner_id,
            note_chunks_table.c.note_id == note_id)
        .order_by(note_chunks_table.c.chunk_index)
        .limit(1)
    )

    with get_session() as session:
        res = session.execute(stmt)
        return res.scalar()