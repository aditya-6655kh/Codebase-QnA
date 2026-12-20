"""Real Postgres checks. Opt in with TEST_DATABASE_URL pointing to a scratch DB."""
import os
import unittest
from uuid import uuid4

import numpy as np

from src.database import connection, get_repository, init_database, replace_repository, structural_context
from src.models import CodeChunk, Repository
from src.retrieval.search import search


@unittest.skipUnless(os.environ.get("TEST_DATABASE_URL"), "Set TEST_DATABASE_URL for Postgres integration tests")
class DatabaseTests(unittest.TestCase):
    def test_hybrid_search_context_repository_isolation_and_atomic_replace(self):
        dsn = os.environ["TEST_DATABASE_URL"]
        init_database(dsn)
        repo = Repository(str(uuid4()), "https://github.com/test/" + uuid4().hex, "a" * 40)
        other = Repository(str(uuid4()), "https://github.com/test/" + uuid4().hex, "b" * 40)
        def chunk(key, kind, symbol, parent, content, start):
            return CodeChunk(uuid4().hex, repo.id, "a.py", "python", kind, symbol, parent,
                             start, start, content)
        method = chunk("method", "method", "Signer.sign", "Signer", "def sign(value): return hmac(value)", 3)
        header = chunk("class", "class", "Signer", None, "class Signer:", 2)
        imports = chunk("imports", "module", None, None, "import hmac", 1)
        chunks = [method, header, imports]
        vectors = np.zeros((3, 384), dtype=np.float32)
        vectors[0, 0] = 1
        vectors[1:, 1] = 1
        query = vectors[0]
        with connection(dsn) as conn, conn.transaction(force_rollback=True):
            try:
                replace_repository(conn, repo, chunks, vectors)
                foreign = CodeChunk(uuid4().hex, other.id, "a.py", "python", "function", "sign", None,
                                    1, 1, "def sign(value): return hmac(value)")
                replace_repository(conn, other, [foreign], vectors[:1])
                hits = search(conn, repo.id, "hmac sign", query)
                self.assertTrue(hits)
                self.assertEqual(hits[0].chunk.chunk_id, method.chunk_id)
                self.assertIsNotNone(hits[0].vector_rank)
                self.assertIsNotNone(hits[0].lexical_rank)
                self.assertTrue(all(h.chunk.repo_id == repo.id for h in hits))
                self.assertEqual({c.chunk_id for c in structural_context(conn, method)},
                                 {header.chunk_id, imports.chunk_id})
                self.assertEqual(get_repository(conn, repo.id), repo)
                # Duplicate IDs force an insertion failure after deletion: old chunks must survive.
                with self.assertRaises(Exception):
                    replace_repository(conn, repo, [method, method], vectors[:2])
                count = conn.execute("SELECT count(*) AS n FROM code_chunks WHERE repo_id=%s", (repo.id,)).fetchone()["n"]
                self.assertEqual(count, 3)
                replace_repository(conn, repo, [method], vectors[:1])
                count = conn.execute("SELECT count(*) AS n FROM code_chunks WHERE repo_id=%s", (repo.id,)).fetchone()["n"]
                self.assertEqual(count, 1)
            finally:
                conn.execute("DELETE FROM code_chunks WHERE repo_id IN (%s,%s)", (repo.id, other.id))
                conn.execute("DELETE FROM repositories WHERE id IN (%s,%s)", (repo.id, other.id))


if __name__ == "__main__":
    unittest.main()
