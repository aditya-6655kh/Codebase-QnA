from src.models import CodeChunk, SearchHit


def reciprocal_rank_fusion(vector: list[CodeChunk], lexical: list[CodeChunk],
                           k: int = 60) -> list[SearchHit]:
    if k < 0:
        raise ValueError("RRF constant must be nonnegative.")
    chunks, ranks = {}, {}
    for slot, results in enumerate((vector, lexical)):
        seen = set()
        for rank, chunk in enumerate(results, 1):
            if chunk.chunk_id in seen:
                continue
            seen.add(chunk.chunk_id)
            chunks[chunk.chunk_id] = chunk
            ranks.setdefault(chunk.chunk_id, [None, None])[slot] = rank
    hits = [SearchHit(chunks[key], vr, lr,
                      sum(1 / (k + r) for r in (vr, lr) if r is not None))
            for key, (vr, lr) in ranks.items()]
    return sorted(hits, key=lambda h: (-h.rrf_score, h.chunk.chunk_id))
