from src.models import CodeChunk, SearchHit


def reciprocal_rank_fusion(vector: list[CodeChunk], lexical: list[CodeChunk],
                           k: int = 60, vector_weight: float = 1.0,
                           lexical_weight: float = 1.0) -> list[SearchHit]:
    if k < 0:
        raise ValueError("RRF constant must be nonnegative.")
    if vector_weight < 0 or lexical_weight < 0:
        raise ValueError("RRF weights must be nonnegative.")
    chunks, ranks = {}, {}
    for slot, results in enumerate((vector, lexical)):
        seen = set()
        for rank, chunk in enumerate(results, 1):
            if chunk.chunk_id in seen:
                continue
            seen.add(chunk.chunk_id)
            chunks[chunk.chunk_id] = chunk
            ranks.setdefault(chunk.chunk_id, [None, None])[slot] = rank
    weights = (vector_weight, lexical_weight)
    hits = [SearchHit(chunks[key], vr, lr,
                      sum(w / (k + r) for w, r in zip(weights, (vr, lr)) if r is not None))
            for key, (vr, lr) in ranks.items()]
    return sorted(hits, key=lambda h: (-h.rrf_score, h.chunk.chunk_id))
