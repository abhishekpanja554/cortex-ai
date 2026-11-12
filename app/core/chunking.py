import tiktoken


def chunk_text(text: str, chunk_size_tokens: int, chunk_overlap_tokens: int) -> list[str]:
    if not text:
        return []

    if chunk_size_tokens <= chunk_overlap_tokens:
        raise ValueError(
            "chunk_size_tokens must be strictly greater than chunk_overlap_tokens to prevent infinite loops.")
    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(text, disallowed_special=())
    if len(tokens) <= chunk_size_tokens:
        return [text]

    chunks = []
    step_size = chunk_size_tokens - chunk_overlap_tokens
    for i in range(0, len(tokens), step_size):
        window_tokens = tokens[i: i + chunk_size_tokens]
        chunk_str = encoding.decode(window_tokens)
        chunks.append(chunk_str)
        if i + chunk_size_tokens >= len(tokens):
            break

    return chunks


def chunk_note(title: str | None, body: str | None, chunk_size_tokens: int, chunk_overlap_tokens: int) -> list[str]:
    """Chunk the body, then put the title at the top of every chunk so later chunks keep the note's context.

    The token window applies to the body only; the title rides on top, so a chunk can run slightly
    over chunk_size_tokens. A title-only note becomes one chunk so it stays searchable.
    """
    title = (title or "").strip()
    chunks = chunk_text(body, chunk_size_tokens, chunk_overlap_tokens) if body and body.strip() else []
    if not title:
        return chunks
    if not chunks:
        return [title]
    return [f"{title}\n\n{chunk}" for chunk in chunks]