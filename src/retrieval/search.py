import re

import numpy as np

from src.database import CHUNK_COLUMNS, as_chunk
from src.retrieval.fusion import reciprocal_rank_fusion

# Lexical weight in RRF, fixed before re-measuring (not fitted to the dev set).
# The vector side is the stronger ranker on the benchmark, so keyword matches
# break ties and add candidates rather than outvoting it.
LEXICAL_WEIGHT = 0.5

# English function words and question words. Under the 'simple' dictionary they
# are indexed like any other token, so ORing them matches nearly every chunk and
# drowns out identifier matches. Python keywords that double as English words
# ("if", "not", "return") are dropped too: they occur in almost every chunk.
STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing done down
during each either else ever every few for from further get gets got had has
have having he her here hers him his how however i if in into is it its itself
just let lets made make makes many may me might more most much must my neither
no nor not of off on once one only or other our out over own per rather same
she should so some such than that the their them then there these they this
those through thus to too under until up upon us use used uses using very via
was we were what when whenever where whether which while who whom whose why
will with within without would you your
""".split())


def lexical_query(question: str, drop_stopwords: bool = True) -> str:
    # OR preserves recall when a natural-language query contains many absent words.
    # PostgreSQL's simple dictionary keeps code identifiers; no claim of BM25.
    # Same split as search_vector in schema.sql: self.sign is the words self and sign.
    tokens = dict.fromkeys(re.findall(r"\w+", question.lower(), re.UNICODE))
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return " | ".join(list(tokens)[:64])


def search(conn, repo_id: str, question: str, query_embedding,
           top_k: int = 6, candidates: int = 30,
           lexical_weight: float = LEXICAL_WEIGHT, drop_stopwords: bool = True,
           docs: bool = False):
    """Search code by default, or only README/documentation sections with docs=True."""
    vector = np.asarray(query_embedding, dtype=np.float32)
    if vector.shape != (384,) or not np.isfinite(vector).all():
        raise ValueError("Query embedding must be a finite 384d vector.")
    vector_rows = conn.execute(
        "SELECT " + CHUNK_COLUMNS + " FROM code_chunks WHERE repo_id=%s "
        "AND (language <> 'python') = %s "
        "AND embedding IS NOT NULL ORDER BY embedding <=> %s, id LIMIT %s",
        (repo_id, docs, vector, candidates),
    ).fetchall()
    query = lexical_query(question, drop_stopwords)
    lexical_rows = conn.execute(
        "SELECT " + CHUNK_COLUMNS + " FROM code_chunks, to_tsquery('simple', %s) AS q "
        "WHERE repo_id=%s AND (language <> 'python') = %s AND search_vector @@ q "
        "ORDER BY ts_rank_cd(search_vector, q) DESC, id LIMIT %s",
        (query, repo_id, docs, candidates),
    ).fetchall() if query else []
    return reciprocal_rank_fusion([as_chunk(r) for r in vector_rows],
                                  [as_chunk(r) for r in lexical_rows],
                                  lexical_weight=lexical_weight)[:top_k]
