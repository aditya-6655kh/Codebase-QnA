import re

import numpy as np

from src.database import CHUNK_COLUMNS, as_chunk
from src.retrieval.fusion import reciprocal_rank_fusion


def lexical_query(question: str) -> str:
    # OR preserves recall when a natural-language query contains many absent words.
    # PostgreSQL's simple dictionary keeps code identifiers; no claim of BM25.
    tokens = list(dict.fromkeys(re.findall(r"\w+", question.lower(), re.UNICODE)))[:64]
    return " | ".join(tokens)


def search(conn, repo_id: str, question: str, query_embedding,
           top_k: int = 6, candidates: int = 30):
    vector = np.asarray(query_embedding, dtype=np.float32)
    if vector.shape != (384,) or not np.isfinite(vector).all():
        raise ValueError("Query embedding must be a finite 384d vector.")
    vector_rows = conn.execute(
        "SELECT " + CHUNK_COLUMNS + " FROM code_chunks WHERE repo_id=%s "
        "AND embedding IS NOT NULL ORDER BY embedding <=> %s, id LIMIT %s",
        (repo_id, vector, candidates),
    ).fetchall()
    query = lexical_query(question)
    lexical_rows = conn.execute(
        "SELECT " + CHUNK_COLUMNS + " FROM code_chunks, to_tsquery('simple', %s) AS q "
        "WHERE repo_id=%s AND search_vector @@ q "
        "ORDER BY ts_rank_cd(search_vector, q) DESC, id LIMIT %s",
        (query, repo_id, candidates),
    ).fetchall() if query else []
    return reciprocal_rank_fusion([as_chunk(r) for r in vector_rows],
                                 [as_chunk(r) for r in lexical_rows])[:top_k]
