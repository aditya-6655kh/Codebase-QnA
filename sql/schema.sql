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
    CHECK (start_line >= 1),
    CHECK (end_line >= start_line)
);

-- PostgreSQL's parser keeps self.sign, a/b.py and <x> as single tokens, which hides the
-- names inside them. Splitting on non-word characters matches lexical_query() in search.py.
-- Databases created before this: drop the old column (and its index) so it is rebuilt once.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_attrdef d
        JOIN pg_attribute a ON a.attrelid = d.adrelid AND a.attnum = d.adnum
        WHERE d.adrelid = 'code_chunks'::regclass AND a.attname = 'search_vector'
          AND pg_get_expr(d.adbin, d.adrelid) NOT LIKE '%regexp_replace%'
    ) THEN
        ALTER TABLE code_chunks DROP COLUMN search_vector;
    END IF;
END $$;

ALTER TABLE code_chunks ADD COLUMN IF NOT EXISTS search_vector TSVECTOR GENERATED ALWAYS AS (
    to_tsvector('simple', regexp_replace(content, '\W+', ' ', 'g'))
) STORED;

CREATE INDEX IF NOT EXISTS idx_chunks_fts ON code_chunks USING GIN(search_vector);
CREATE INDEX IF NOT EXISTS idx_chunks_repo ON code_chunks(repo_id);
