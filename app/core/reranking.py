from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        """Score every chunk of every candidate note; return one result per note.

        A note scores as its best chunk, and that chunk becomes its chunk_text (the source text).
        """
        pairs = []
        owner_index = []
        for i, c in enumerate(candidates):
            for text in c.get("chunks") or [c["chunk_text"]]:
                pairs.append((query, text))
                owner_index.append(i)
        if not pairs:
            return []

        scores = self.model.predict(pairs)
        best: dict[int, tuple[float, str]] = {}
        for i, (_, text), score in zip(owner_index, pairs, scores):
            if i not in best or score > best[i][0]:
                best[i] = (float(score), text)

        for i, c in enumerate(candidates):
            c["rerank_score"], c["chunk_text"] = best[i]
            c.pop("chunks", None)
        return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:top_k]
