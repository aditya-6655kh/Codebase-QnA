# Codebase Q&A

Ask questions about a Python GitHub repository in your terminal, from its code, README and documentation files, and get answers that cite the exact files and lines they came from. Every citation is a GitHub permalink pinned to the indexed commit.

```text
$ python main.py ask "How does TimestampSigner enforce max_age?"

<answer text, citing sources inline as [1], [2] ...>

[1] src/itsdangerous/timed.py L<start>-L<end>
    https://github.com/pallets/itsdangerous/blob/<commit>/src/itsdangerous/timed.py#L<start>-L<end>
```

The project comes with a retrieval benchmark: 40 labelled questions over two repositories. It compares chunking and retrieval strategies, so design choices rest on measurements and not on guesses.

## Results

Retrieval quality on the 40-question development set (30 questions on ItsDangerous, 10 on Blinker). A hit means a retrieved chunk in the correct file fully contains a labelled evidence span.

| Variant | Chunking | Retrieval | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---|---|---:|---:|---:|---:|---:|
| naive_vector | Fixed 50-line windows | Vector | 0.175 | 0.450 | 0.600 | 0.750 | 0.345 |
| ast_vector | Tree-sitter AST | Vector | **0.375** | 0.625 | 0.825 | 0.900 | **0.535** |
| ast_hybrid_original | Tree-sitter AST | Vector + full-text (every word), RRF | 0.225 | 0.475 | 0.775 | 0.900 | 0.416 |
| ast_hybrid_stopwords | Tree-sitter AST | Vector + full-text (stopwords removed), RRF | 0.325 | 0.650 | 0.825 | 0.950 | 0.515 |
| **ast_hybrid** | **Tree-sitter AST** | **Stopwords removed, lexical weight 0.5** | 0.325 | **0.675** | **0.875** | **0.950** | 0.527 |
| ast_hybrid_reranked | Tree-sitter AST | ast_hybrid + cross-encoder | 0.350 | 0.625 | 0.750 | **0.950** | 0.517 |

What the numbers show:

- **Chunking along syntax beats fixed windows by a wide margin.** Splitting code at functions, methods and classes raised Hit@5 from 0.60 to 0.825.
- **The first hybrid query was broken by filler words.** It ORed every word of the question, and the `simple` dictionary keeps words like "how" and "does", so nearly every chunk matched. Removing English stopwords raised hybrid Hit@5 from 0.775 to 0.825. Halving the full-text side's weight in the fusion raised it to 0.875.
- **Hybrid retrieval beats vector search at Hit@3, Hit@5 and Hit@10**, gaining three questions at Hit@5 and losing one. Vector search alone still has slightly better Hit@1 and MRR.
- **A general passage reranker does not carry over cleanly to code.** The MS MARCO cross-encoder raised Hit@1 but lowered Hit@3 and Hit@5.
- **Finding names inside dotted calls cost one question at Hit@5.** Full-text search used to store `self.sign` as one word, so a search for `sign` missed it. Fixing that moved `ast_hybrid` Hit@5 from 0.900 to 0.875 and Hit@10 from 0.925 to 0.950. The fix was kept because it corrects a real gap, not because of the score.

The reranker exists only in the benchmark. The chat CLI uses `ast_hybrid`.

The stopword list and the 0.5 weight were chosen before the re-run, and only one weight was tried. The two vector rows reproduce the original baseline exactly. The set is still small and was written for development, so read it as a comparison between variants, not as a claim about unseen repositories. The held-out set on the roadmap is what will test these choices. See [eval/README.md](eval/README.md) for the full method and its limitations.

A separate set of 15 documentation questions gives Hit@3 of 0.867 for the documentation search. With the README opening included, the needed passage reaches the model for 14 of 15.

## How it works

```text
GitHub URL ─► clone (pinned commit) ─► filter files ─► code chunks + docs sections
                                                               │
                                              BGE-small embeddings (local)
                                                               ▼
                                   PostgreSQL: pgvector(384) + tsvector
                                                               │
question ─► embed ─► vector top-30 ┐                           │
          └─► full-text top-30 ────┴─► weighted RRF ─► top 6 code + 3 docs + context
                                                               ▼
                                LLM answer with source IDs ─► validated citations
```

**Chunking along syntax.** Tree-sitter extracts functions, async and decorated functions, and classes, keeping the original source lines. Small classes stay whole. Larger classes are split into a header, methods with qualified names (`Signer.unsign`), and body statements, so no full-class chunk is duplicated. If part of a file cannot be parsed, such as syntax newer than the grammar, the intact top-level statements are still chunked normally and only the rest becomes plain windows of up to 50 lines.

**Documentation by heading.** Markdown and RST files, plus files such as `README`, `CHANGES` and `LICENSE`, are split at their headings into sections of up to about 1,500 characters. Each section keeps its original lines and is embedded with its heading path (`ItsDangerous > Installing`). Issue and pull request templates are skipped.

**Skipped folders.** `.git`, `node_modules`, caches and virtual environments are always skipped. `build`, `dist` and `vendor` are skipped only at the repository root, and `index` prints any it leaves out.

**One database.** PostgreSQL holds source metadata, 384-dimension embeddings and a generated `tsvector` column. The repositories are small, so search uses exact cosine-distance scans and avoids tuning an approximate index. Re-indexing replaces a repository's chunks in a single transaction, and only after parsing and embedding succeed.

**Local embeddings.** `BAAI/bge-small-en-v1.5` runs locally and uses its retrieval instruction on queries. Functions longer than the model's input window are embedded as overlapping token windows, then mean-pooled into one vector per chunk. This keeps the whole function covered, though small details in very long functions can get diluted.

**Hybrid retrieval.** Vector and full-text search each return up to 30 candidates, merged with weighted reciprocal rank fusion (`sum weight / (60 + rank)`, weight 1.0 for vector and 0.5 for full-text). The full-text query ORs the question's words after dropping English stopwords, and uses Postgres's own `ts_rank_cd` ranking, not BM25. Both sides split text at every non-word character, so `sign` finds `self.sign(...)`. Code and documentation are searched separately and have separate context budgets, so documentation neither displaces nor shortens code. Code gets up to 16,000 characters: the top 6 hits, then same-file imports and the enclosing class. Documentation gets up to 8,000 more: the opening section of the root README, then the top 3 sections.

**Citations the model cannot fake.** The LLM receives sources with fixed IDs and numbered lines and cites by ID only. The answer is held back until every cited ID is checked against the sources supplied. Unknown IDs and other source references, such as `[Source 9]`, are rejected, and valid IDs are replaced with file and line ranges and commit-pinned links. The model never writes file paths or line numbers itself.

**Multi-turn chat.** `chat` keeps the last four exchanges and rewrites follow-up questions into standalone queries before retrieval.

## Quickstart

Requirements: Python 3.14, Git, Docker, and an API key for an OpenAI-compatible chat endpoint (Groq is configured by default).

```bash
python3.14 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.lock
cp .env.example .env                 # then set LLM_API_KEY

docker compose up -d --wait          # Postgres 17 + pgvector on 127.0.0.1:5433
python main.py init-db
```

Index a repository and ask questions:

```bash
python main.py index https://github.com/pallets/itsdangerous
python main.py ask "How does Signer detect an invalid signature?"
python main.py chat                  # /clear resets history, /exit quits
```

**Upgrading an older database:** run `python main.py init-db` once to rebuild the keyword index; embeddings are kept. Then run `index` again on each repository to add its documentation and pick up the chunking fixes.

If more than one repository is indexed, pass `--repo-id UUID`. To answer a file of questions and save the transcript:

```bash
python main.py questions examples/questions.txt --output .cache/answers.json
```

Questions in the file are answered independently. Add `--follow-ups` only when the file is meant to be one conversation. The transcript records answers, not retrieval metrics. If a question fails, its error is recorded, the rest continue, and the command exits with code 1.

On the first run, the Python grammar and the embedding model are downloaded into `.cache/`.

**Privacy:** the LLM provider receives your questions and the retrieved source excerpts. In `chat`, it also receives recent question-and-answer history so follow-ups can be rewritten.

## Configuration

Set in `.env`. Variables already in the environment take precedence.

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `postgresql://codebase_qa:codebase_qa@127.0.0.1:5433/codebase_qa` | Postgres with the `vector` extension |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Any OpenAI-compatible chat completions endpoint |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Answer model |
| `LLM_API_KEY` | | Your key |
| `EMBEDDING_DEVICE` | `auto` | `auto` uses CUDA if the installed torch supports it, otherwise CPU. `cuda` fails if it isn't available |
| `EMBEDDING_CACHE` | `.cache/models` | Where model weights are stored |

The LLM client uses only the Python standard library, with no provider SDK, and sends an explicit User-Agent (Groq required one). Rate-limit (HTTP 429) responses are retried up to three times, following `Retry-After` with each wait capped at 60 seconds. If the model's answer fails citation checks, it gets one formatting retry, which is validated just as strictly.

All package versions, including transitive ones, are pinned in `requirements.lock`. The pinned torch wheel from PyPI is CPU-only, so embeddings currently run on CPU.

## Reproducing the benchmark

Clone the two repositories listed in `eval/questions.json` and check out their exact `commit_sha` values. Then run:

```bash
python evaluate.py --repo itsdangerous=path/to/itsdangerous --repo blinker=path/to/blinker --output eval/results/my_run.json
```

The runner refuses a wrong commit, a dirty checkout, evidence text that has changed, or a missing repository. It indexes into temporary tables, so the chat index is left untouched. Each run writes a JSON report (per-question top-10 chunks, metrics, configuration, dataset hash) and a matching `.md` table. The table above comes from `eval/results/word_split.json`. `lexical_fix.json` holds the run before full-text search split dotted names, and `baseline.json` the original run. `baseline.json` is the default output path, so pass `--output` to keep it.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover file filtering, documentation sections, AST spans, decorators, qualified names, CRLF and Unicode handling, RRF ranking, citation rejection, follow-up rewriting, and evaluation metrics. To include the PostgreSQL integration tests (both retrieval branches, repository isolation, transactional rollback, class context, search column upgrade), point `TEST_DATABASE_URL` at a scratch database. The tests create temporary rows and remove them afterward.

Last full run (26 December 2026, Windows): all 73 tests passed, including the PostgreSQL integration tests, and `pip check` was clean. ItsDangerous indexed to 303 code chunks from 14 Python files and 51 sections from 13 documentation files at commit `672971d`. Requests gave 1,403 code chunks from 36 files at commit `76dfda3`. In an earlier run (5 November 2026), ten live answers completed with citations that were checked against the original source text. This confirms the pipeline runs and citations point to the right lines. It does not measure answer correctness.

Note on Tree-sitter 0.26.0: its line-position accessors crashed natively on some files ([py-tree-sitter #500](https://github.com/tree-sitter/py-tree-sitter/issues/500)). The chunker works around this by computing line numbers from UTF-8 byte offsets and never reading `Point.row` or `Point.column`.

## Limitations

- Python repositories only: `.py` files and documentation are read, but not configuration files, other languages or Git history. Files that are not UTF-8 are skipped.
- Documentation can be out of date. The model is told to trust the code when the two disagree, but that is not checked.
- Citation checks prove that a cited span was given to the model, not that every claim in the answer is supported by it.
- Long functions are cut to fit the context budget (16,000 characters of code in total, 4,000 per source), so lines near the end of a function can be missed.
- Nested functions stay inside their enclosing function's chunk.
- Definitions inside module-level control flow (for example `if TYPE_CHECKING:`) stay inside their enclosing statement.
- The benchmark is a small development set, not a held-out test.

## Project layout

```text
src/
  ingestion/    clone.py, filter.py         clone at a commit, select Python and docs files
  chunking/     parser.py, chunker.py       Tree-sitter AST chunks
                documents.py                README and docs sections
  retrieval/    embedder.py, search.py, fusion.py
  evaluation/   metrics.py                  Hit@k, MRR
  answer.py     context building, citation checks
  llm.py        OpenAI-compatible HTTPS client
  database.py, models.py, cli.py, config.py
sql/schema.sql
eval/           questions.json, doc_questions.json, results/
evaluate.py     benchmark runner
main.py         CLI entry point
```

## Roadmap

Implemented: the terminal chat with citations (Phase 1), the retrieval benchmark (Phase 2), and the lexical query fix (stopwords removed, weighted fusion), re-measured on the benchmark.

Planned, not yet built:

- Held-out questions on a third repository
- HTTP API (`/index`, `/ask`)
- Web UI
- Background indexing queue
- Incremental re-indexing from commit diffs