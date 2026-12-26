"""SQL persistence; one atomic replacement per successfully indexed repository."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from src.models import CodeChunk, Repository

CHUNK_COLUMNS = "id, repo_id, file_path, language, chunk_type, symbol_name, parent_symbol, start_line, end_line, content"

README_NAMES = ["readme.md", "readme.markdown", "readme.rst", "readme.txt", "readme"]


def init_database(dsn: str):
    schema = Path(__file__).resolve().parents[1] / "sql" / "schema.sql"
    with psycopg.connect(dsn, connect_timeout=10) as conn:
        conn.execute(schema.read_text(encoding="utf-8"))


@contextmanager
def connection(dsn: str):
    with psycopg.connect(dsn, connect_timeout=10, row_factory=dict_row) as conn:
        register_vector(conn)
        yield conn


def as_chunk(row) -> CodeChunk:
    return CodeChunk(str(row["id"]), str(row["repo_id"]), row["file_path"],
                     row["language"], row["chunk_type"], row["symbol_name"],
                     row["parent_symbol"], row["start_line"], row["end_line"], row["content"])


def replace_repository(conn, repo: Repository, chunks: list[CodeChunk], embeddings):
    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.shape != (len(chunks), 384) or not np.isfinite(vectors).all():
        raise ValueError("Expected one finite 384d embedding per chunk.")
    if any(c.repo_id != repo.id for c in chunks):
        raise ValueError("Chunk belongs to another repository.")
    with conn.transaction():
        conn.execute(
            "INSERT INTO repositories(id, github_url, commit_sha) VALUES (%s,%s,%s) "
            "ON CONFLICT(id) DO UPDATE SET commit_sha=EXCLUDED.commit_sha, indexed_at=NOW()",
            (repo.id, repo.github_url, repo.commit_sha),
        )
        conn.execute("DELETE FROM code_chunks WHERE repo_id=%s", (repo.id,))
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO code_chunks(" + CHUNK_COLUMNS + ", embedding) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                [(c.chunk_id, c.repo_id, c.file_path, c.language, c.chunk_type,
                  c.symbol_name, c.parent_symbol, c.start_line, c.end_line, c.content, v)
                 for c, v in zip(chunks, vectors, strict=True)],
            )


def get_repository(conn, repo_id: str | None = None) -> Repository:
    rows = conn.execute(
        "SELECT id, github_url, commit_sha FROM repositories "
        + ("WHERE id=%s" if repo_id else "ORDER BY indexed_at DESC LIMIT 2"),
        (repo_id,) if repo_id else (),
    ).fetchall()
    if len(rows) != 1:
        raise ValueError("Index a repository first; use --repo-id if multiple repositories exist.")
    row = rows[0]
    return Repository(str(row["id"]), row["github_url"], row["commit_sha"])


def project_overview(conn, repo_id: str) -> list[CodeChunk]:
    """The opening section of the root README: broad questions rarely retrieve it by search."""
    rows = conn.execute(
        "SELECT " + CHUNK_COLUMNS + " FROM code_chunks WHERE repo_id=%s AND chunk_type='section' "
        "AND file_path ILIKE 'readme%%' AND file_path NOT LIKE '%%/%%' "
        # Plain names first: README.md must beat README_CN.md whatever the database collation.
        "ORDER BY COALESCE(array_position(%s::text[], lower(file_path)), 99), "
        "file_path COLLATE \"C\", start_line LIMIT 1", (repo_id, README_NAMES),
    ).fetchall()
    return [as_chunk(row) for row in rows]


def structural_context(conn, chunk: CodeChunk) -> list[CodeChunk]:
    """Fetch imports and the enclosing class from the same pinned file/repository."""
    rows = conn.execute(
        "SELECT " + CHUNK_COLUMNS + " FROM code_chunks "
        "WHERE repo_id=%s AND file_path=%s AND id<>%s AND "
        "((chunk_type='class' AND symbol_name=%s) OR "
        "(chunk_type='module' AND (ltrim(content) LIKE 'import %%' "
        "OR ltrim(content) LIKE 'from %%'))) "
        # Class first: in files with many imports the limit would otherwise drop it.
        "ORDER BY (chunk_type='class') DESC, start_line LIMIT 8",
        (chunk.repo_id, chunk.file_path, chunk.chunk_id, chunk.parent_symbol),
    ).fetchall()
    return [as_chunk(row) for row in rows]
