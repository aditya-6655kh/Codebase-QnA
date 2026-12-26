"""Real Postgres checks. Opt in with TEST_DATABASE_URL pointing to a scratch DB."""
import os
import unittest
from uuid import uuid4

import numpy as np
import psycopg
from psycopg.conninfo import make_conninfo

from src.database import connection, get_repository, init_database, project_overview, replace_repository, structural_context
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


    def test_class_header_survives_many_imports(self):
        dsn = os.environ["TEST_DATABASE_URL"]
        init_database(dsn)
        repo = Repository(str(uuid4()), "https://github.com/test/" + uuid4().hex, "a" * 40)
        def chunk(kind, symbol, parent, content, line):
            return CodeChunk(uuid4().hex, repo.id, "a.py", "python", kind, symbol, parent, line, line, content)
        imports = [chunk("module", None, None, f"import m{i}", i) for i in range(1, 13)]
        header = chunk("class", "Signer", None, "class Signer:", 20)
        method = chunk("method", "Signer.sign", "Signer", "def sign(value): return value", 21)
        chunks = [*imports, header, method]
        with connection(dsn) as conn, conn.transaction(force_rollback=True):
            replace_repository(conn, repo, chunks, np.ones((len(chunks), 384), dtype=np.float32))
            context = structural_context(conn, method)
        self.assertEqual([c.chunk_id for c in context], [c.chunk_id for c in [header, *imports[:7]]])


    def test_overview_is_the_first_section_of_the_root_readme(self):
        dsn = os.environ["TEST_DATABASE_URL"]
        init_database(dsn)
        repo = Repository(str(uuid4()), "https://github.com/test/" + uuid4().hex, "a" * 40)
        def section(path, line):
            return CodeChunk(uuid4().hex, repo.id, path, "markdown", "section", "T", None, line, line, "text")
        chunks = [section("docs/README.md", 1), section("Readme.md", 9), section("Readme.md", 1), section("a.md", 1)]
        with connection(dsn) as conn, conn.transaction(force_rollback=True):
            replace_repository(conn, repo, chunks, np.ones((4, 384), dtype=np.float32))
            self.assertEqual(project_overview(conn, repo.id), [chunks[2]])
            replace_repository(conn, repo, chunks[:1], np.ones((1, 384), dtype=np.float32))
            self.assertEqual(project_overview(conn, repo.id), [])

    def test_docs_and_code_are_searched_separately(self):
        dsn = os.environ["TEST_DATABASE_URL"]
        init_database(dsn)
        repo = Repository(str(uuid4()), "https://github.com/test/" + uuid4().hex, "a" * 40)
        code = CodeChunk(uuid4().hex, repo.id, "a.py", "python", "function", "install", None, 1, 1, "def install(): pass")
        doc = CodeChunk(uuid4().hex, repo.id, "README.md", "markdown", "section", "Install", None, 1, 1, "install it")
        vectors = np.ones((2, 384), dtype=np.float32)
        with connection(dsn) as conn, conn.transaction(force_rollback=True):
            replace_repository(conn, repo, [code, doc], vectors)
            for docs, expected in ((False, code), (True, doc)):
                hits = search(conn, repo.id, "install", vectors[0], docs=docs)
                self.assertEqual([h.chunk for h in hits], [expected])
                self.assertEqual((hits[0].vector_rank, hits[0].lexical_rank), (1, 1))


    def test_plain_readme_wins_over_translations_in_any_collation(self):
        dsn = os.environ["TEST_DATABASE_URL"]
        init_database(dsn)
        repo = Repository(str(uuid4()), "https://github.com/test/" + uuid4().hex, "a" * 40)
        def section(path):
            return CodeChunk(uuid4().hex, repo.id, path, "markdown", "section", "T", None, 1, 1, "text")
        with connection(dsn) as conn, conn.transaction(force_rollback=True):
            for plain in ("README.md", "Readme.rst", "README"):
                for other in ("README_CN.md", "README-ja.md", "README.de.md"):
                    with self.subTest(plain=plain, other=other):
                        chunks = [section(other), section(plain)]
                        replace_repository(conn, repo, chunks, np.ones((2, 384), dtype=np.float32))
                        self.assertEqual(project_overview(conn, repo.id), [chunks[1]])
            only = [section("README_CN.md")]
            replace_repository(conn, repo, only, np.ones((1, 384), dtype=np.float32))
            self.assertEqual(project_overview(conn, repo.id), only)

    def test_names_inside_dotted_calls_and_paths_are_found(self):
        dsn = os.environ["TEST_DATABASE_URL"]
        init_database(dsn)
        repo = Repository(str(uuid4()), "https://github.com/test/" + uuid4().hex, "a" * 40)
        for content, question in (("self.sign(value)", "sign"), ("hmac.new(key)", "hmac"),
                                  ("open('src/config.py')", "config"), ("self.max_age", "max_age"),
                                  ("a<limit and b>c", "limit"), ("self.sign(value)", "What calls self.sign?")):
            with self.subTest(content=content), connection(dsn) as conn, conn.transaction(force_rollback=True):
                chunk = CodeChunk(uuid4().hex, repo.id, "a.py", "python", "module", None, None, 1, 1, content)
                replace_repository(conn, repo, [chunk], np.ones((1, 384), dtype=np.float32))
                hits = search(conn, repo.id, question, np.ones(384, dtype=np.float32))
                self.assertEqual(hits[0].lexical_rank, 1)

    def test_init_db_upgrades_old_search_column_once_and_keeps_embeddings(self):
        dsn = os.environ["TEST_DATABASE_URL"]
        init_database(dsn)
        schema = "upgrade_" + uuid4().hex
        old = make_conninfo(dsn, options=f"-csearch_path={schema},public")
        with psycopg.connect(dsn, autocommit=True) as admin:
            admin.execute(f"CREATE SCHEMA {schema}")
            try:
                admin.execute(f"""
                    CREATE TABLE {schema}.repositories (LIKE public.repositories INCLUDING ALL);
                    CREATE TABLE {schema}.code_chunks (LIKE public.code_chunks INCLUDING ALL);
                    ALTER TABLE {schema}.code_chunks DROP COLUMN search_vector;
                    ALTER TABLE {schema}.code_chunks ADD COLUMN search_vector TSVECTOR
                        GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED;
                    CREATE INDEX idx_chunks_fts ON {schema}.code_chunks USING GIN(search_vector);""")
                repo = Repository(str(uuid4()), "https://github.com/test/upgrade", "a" * 40)
                chunk = CodeChunk("c", repo.id, "a.py", "python", "module", None, None, 1, 1, "self.sign(value)")
                vector = np.arange(1, 385, dtype=np.float32)
                with connection(old) as conn:
                    replace_repository(conn, repo, [chunk], [vector])
                    self.assertIsNone(search(conn, repo.id, "sign", vector)[0].lexical_rank)
                files = []
                for _ in range(2):
                    init_database(old)
                    with connection(old) as conn:
                        self.assertEqual(search(conn, repo.id, "sign", vector)[0].lexical_rank, 1)
                        row = conn.execute("SELECT embedding, pg_relation_filenode('code_chunks') AS file, "
                                           "pg_relation_filenode('idx_chunks_fts') AS idx FROM code_chunks").fetchone()
                        np.testing.assert_array_equal(np.asarray(row["embedding"].to_list()
                                                      if hasattr(row["embedding"], "to_list") else row["embedding"]), vector)
                        files.append((row["file"], row["idx"]))
                self.assertEqual(files[0], files[1], "a second init-db must not rebuild anything")
            finally:
                admin.execute(f"DROP SCHEMA {schema} CASCADE")


if __name__ == "__main__":
    unittest.main()
