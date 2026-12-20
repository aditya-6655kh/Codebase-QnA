CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS repositories (
    id UUID PRIMARY KEY,
    github_url TEXT NOT NULL UNIQUE,
    commit_sha TEXT NOT NULL,
    indexed_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS code_chunks (
    id TEXT PRIMARY KEY,
    repo_id UUID NOT NULL REFERENCES repositories(id),
    file_path TEXT NOT NULL,
    language TEXT NOT NULL,
    chunk_type TEXT NOT NULL,
    symbol_name TEXT,
    parent_symbol TEXT,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(384),
    search_vector TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('simple', content)
    ) STORED,
    CHECK (start_line >= 1),
    CHECK (end_line >= start_line)
);

CREATE INDEX IF NOT EXISTS idx_chunks_fts ON code_chunks USING GIN(search_vector);
CREATE INDEX IF NOT EXISTS idx_chunks_repo ON code_chunks(repo_id);
