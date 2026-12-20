# Phase 1: codebase Q&A CLI
Working directory: `C:\Users\Aditya\codex projects\codebase qna bot` (outside OneDrive).

```powershell
Set-Location -LiteralPath 'C:\Users\Aditya\codex projects\codebase qna bot'
```

The virtual environment was recreated at this location; use its `.venv\Scripts\python.exe`. The original OneDrive folder is retained as a backup. Open this new folder in Codex for future work.

Index a small public GitHub repository containing Python, then ask questions in the terminal. Answers use stored source coordinates and commit-pinned GitHub links. Phase 1 supplies the chat CLI. Phase 2 adds a separate retrieval evaluation harness; API, UI, queue, and incremental indexing remain outside the implemented scope.

## Phase 2

See [eval/README.md](eval/README.md) for the 40-question, two-repository benchmark and reproduction commands. [Baseline results](eval/results/baseline.md) compare fixed windows, AST vectors, hybrid retrieval, and learned reranking. The reranker is used only in evaluation; chat keeps its Phase 1 behavior.

## Setup (PowerShell)

Use Python 3.14 and Git. Package versions, including transitive dependencies, are pinned in `requirements.lock` to the explicitly approved dependency resolution.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
Copy-Item .env.example .env
```

Edit `.env` with your actual API key. The configured provider is Groq, with base URL `https://api.groq.com/openai/v1` and model `openai/gpt-oss-120b`. The provider interface uses HTTPS chat completions with Python's standard library; no provider SDK is installed. `.env` accepts literal `KEY=value` entries and matching quotes, without shell execution or variable expansion; existing environment variables take precedence.

Start Docker Desktop, then create a local PostgreSQL 17 database with pgvector:

```powershell
docker compose -p codebase-qa-phase1 up -d --wait
.\.venv\Scripts\python.exe main.py init-db
```

The development database listens only on localhost port 5433 and persists in a Docker volume. Alternatively, set `DATABASE_URL` to an existing database with permission to create the `vector` extension and tables. `docker compose -p codebase-qa-phase1 stop` stops this database without deleting its contents.

## Index and ask

```powershell
.\.venv\Scripts\python.exe main.py index https://github.com/pallets/itsdangerous
.\.venv\Scripts\python.exe main.py ask "How does TimestampSigner enforce max_age?"
.\.venv\Scripts\python.exe main.py chat
```

`chat` remembers the last four exchanges and rewrites follow-ups into standalone retrieval queries. Use `/clear` to reset history and `/exit` to quit. If more than one repository is indexed, supply `--repo-id UUID` to choose one.

Run the ten included independent demo questions and save the real responses:

```powershell
.\.venv\Scripts\python.exe main.py questions examples/questions.txt --output .cache/ten-answers.json
```

Add `--follow-ups` only for a question file intended as one conversation. This command produces an answer transcript, not retrieval quality metrics or labeled evaluation data; those belong to Phase 2. The hosted provider receives retrieved source excerpts and questions; chat rewriting also sends recent question/answer history.

The first index downloads the language pack's Python grammar and `BAAI/bge-small-en-v1.5` model into `.cache/`. Subsequent runs reuse them. `EMBEDDING_DEVICE=auto` uses CUDA when the installed approved torch wheel supports it and otherwise uses CPU; `cuda` explicitly fails if unavailable. The PyPI wheel's CUDA support is checked at runtime, and no alternative wheel or extra package is installed automatically.

## Approved layout

```text
src/
  ingestion/clone.py, filter.py
  chunking/parser.py, chunker.py
  retrieval/embedder.py, search.py, fusion.py
  database.py, models.py, answer.py, cli.py
  config.py, llm.py
sql/schema.sql
tests/
examples/questions.txt
main.py
.env.example
pyproject.toml
requirements.lock
compose.yaml
```

## Design decisions

**Semantic chunks.** Tree-sitter extracts functions, decorated/async functions, and classes from original source lines. Short classes stay whole; larger classes use a contiguous header, individual methods with qualified names, and separate body statements, avoiding a duplicate full-class chunk. Nested functions remain within their enclosing function, while malformed Python becomes a truthful file-level fallback.

**Exact source identity.** The approved frozen `CodeChunk`, `SearchHit`, and `Citation` models preserve their fields, and the two approved database tables retain their schemas. Chunk hashes include repository, path, symbol, line span, and content; citations pin the clone's commit rather than its moving default branch. All line numbers are 1-based and inclusive, with CRLF source text preserved.

**One database.** PostgreSQL stores source metadata, `vector(384)` embeddings, and generated `tsvector` content, with the approved GIN and repository indexes. Small repositories use exact cosine-distance scans, avoiding approximate-index tuning at this stage. Reindexing an existing URL replaces its chunks in one transaction only after parsing and embeddings succeed; no commit-diff logic is implemented.

**Hybrid retrieval.** Vector cosine similarity and native full-text `ts_rank_cd` each contribute up to 30 candidates, merged using `sum(1 / (60 + rank))` with 1-based ranks. Lexical terms are combined with OR for recall; this is native PostgreSQL full-text ranking, not BM25. The default answer context starts with six fused hits and adds same-file imports and enclosing-class context.

**Local embeddings.** BGE-small-en-v1.5 produces normalized 384-dimensional vectors and uses its retrieval instruction on queries. Symbols exceeding its input window are embedded as overlapping token windows, then mean-pooled and normalized to retain one vector per semantic chunk. Pooling preserves coverage without pretending that oversized functions fit the model context, though fine-grained details can still be diluted.

**Grounded citations.** The model receives fixed source IDs and numbered source lines, never responsibility for constructing source locations. Output is buffered until unknown/missing source IDs are rejected, then IDs are replaced with file/line citations and commit-pinned permalinks; Phase 1 does not stream unvalidated tokens. Context is bounded to 16,000 characters with up to 4,000 per source, using only complete lines and adjusting cited end lines to the excerpt actually supplied.

**Measurable limitations.** Citation validation proves the referenced span was provided, not that every claim is supported; semantic entailment and retrieval quality still require the Phase 2 evaluation set. Context prefixes can miss relevant lines near the end of long functions, non-UTF-8 Python files are skipped, and definitions inside module control-flow statements remain inside their containing statement. The demo's questions exercise behavior but do not establish hit-rate numbers.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The ordinary suite covers file filtering, AST spans, decorators, qualified names, CRLF and Unicode lines, RRF ranking, citation rejection, source excerpts, follow-up rewriting, and mocked answer orchestration. The first parser test may download the Python grammar if it is not cached.

To include the real database integration test, point `TEST_DATABASE_URL` to a scratch database (the local development database is suitable):

```powershell
$env:TEST_DATABASE_URL = "postgresql://codebase_qa:codebase_qa@127.0.0.1:5433/codebase_qa"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The integration test creates temporary repository rows and removes them afterward. It checks both retrieval branches, repository isolation, structural context, atomic rollback after an insertion failure, and successful replacement of an index.

## Verification status — 5 November 2026

All 32 tests passed, including PostgreSQL/pgvector integration, repeated parsing of a 1,200-line file in a fault-handler subprocess, Groq headers, bounded rate-limit retries, and citation formatting. The approved dependencies pass `pip check`; no dependency versions were changed during repair.

The project is now at `C:\Users\Aditya\codex projects\codebase qna bot`, with a newly created virtual environment and the existing API key and model cache preserved. The OneDrive copy remains a backup. Local database connections use `127.0.0.1` to avoid Windows localhost/IPv6 delays.

The native crash was isolated to Tree-sitter 0.26.0 line-position accessors, consistent with [upstream issue #500](https://github.com/tree-sitter/py-tree-sitter/issues/500). The chunker now derives exact line numbers from UTF-8 byte offsets and never accesses `Point.row` or `Point.column`. The scanner uses an open-file size check and skips directory junctions.

The public itsdangerous repository was indexed successfully: 14 Python files, 303 chunks, commit `672971d66a2ef9f85151e53283113f33d642dabd`. Ten live Groq answers completed with citations; their combined transcript is `.cache/ten-answers.json`. Citation metadata was checked against the stored chunks and exact original source text. This verifies execution and citation coordinates, not semantic correctness or retrieval hit rate.

Groq requires an explicit application User-Agent in this environment. HTTP 429 responses now get up to three retries with Retry-After delays capped at 60 seconds per wait. Citation formatting allows grouped IDs and bracket/line decorations, discards model-supplied coordinates, and still rejects unknown IDs; one failed answer can receive a strictly validated formatting retry. Terminal output uses UTF-8. Embeddings currently use the approved CPU-only torch wheel.
