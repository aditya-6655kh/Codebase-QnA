# Phase 2 retrieval evaluation

Run from the project root with the virtual environment set up and the local PostgreSQL database initialized (`python main.py init-db`, see the main README):

```powershell
docker compose up -d --wait
.\.venv\Scripts\python.exe evaluate.py --repo itsdangerous=.cache/repos/repo-3_t8kxh4 --repo blinker=.cache/repos/repo-p_4xfxwk --output eval/results/my_run.json
```

These are the prepared clones on this machine. For another machine, clone the URLs in `questions.json`, check out their exact `commit_sha` values, and pass each clone as `--repo NAME=PATH`. The runner rejects a wrong commit, dirty checkout, changed evidence text, duplicate question IDs, or missing corpus. It does not execute code from the indexed repositories.

Pass a new filename to `--output`: without it, the run overwrites the saved `eval/results/baseline.json` and `baseline.md`. Every JSON report includes per-question top-10 chunks, metrics, repository commits, dataset hash, package versions, model revisions when available, chunk counts, and configuration. Compare runs with the same dataset hash and model versions. The harness currently loads the named models' default revisions; recorded revisions must be checked when comparing a future run.

## Comparisons

| Variant | Chunking | Retrieval |
|---|---|---|
| naive_vector | Fixed 50-line windows, 10-line overlap | Exact pgvector cosine distance |
| ast_vector | Phase 1 Tree-sitter chunks | Exact pgvector cosine distance |
| ast_hybrid_original | Same AST chunks | PostgreSQL native full-text (every question word ORed) + vector, RRF constant 60, equal weights |
| ast_hybrid_stopwords | Same AST chunks | As above, English stopwords removed from the full-text query |
| ast_hybrid | Same AST chunks | Stopwords removed, full-text weight 0.5 in RRF (what the chat CLI uses) |
| ast_hybrid_reranked | Same AST chunks | Same top-30 `ast_hybrid` pool, CrossEncoder ranking |

All variants use the same filtered Python files, BGE-small-en-v1.5 embeddings, queries, repository scope, and labels. This isolates chunking, hybrid retrieval, and reranking in consecutive comparisons. The naive baseline deliberately uses fixed line windows rather than token windows, which preserves directly comparable source coordinates; `--window-lines` and `--overlap-lines` make that choice explicit.

Reranking uses [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) through the already-approved sentence-transformers package. Its first run downloads model weights, with no package additions or hosted LLM calls. The model was trained for passage ranking, so any improvement on code must be established by the measurements; query/passage inputs are truncated to its configured 512-token limit.

The database tables are connection-local temporary copies of the Phase 1 schema. Writes resolve through `pg_temp`, while `public.repositories` and `public.code_chunks` supply only table definitions. Temporary tables disappear when the connection closes, including on failure; the live chat index is not replaced.

## Labels and scoring

`questions.json` contains 40 agent-authored, source-reviewed development questions: 30 for ItsDangerous and 10 for Blinker. Evidence was selected from source before running retrieval, independently of retrieved chunks. Each item records one or more acceptable evidence spans with exact text; adding multiple spans means that any one is sufficient, not that all are required.

Hit@k is the fraction of questions with at least one retrieved chunk in the correct file fully containing an acceptable evidence span among the first k results. We report k=1,3,5,10, plus reciprocal rank of the first relevant result within ten (MRR@10). Wrong-file matches and partial overlap do not count. Summary scores are micro-averaged over questions, with separate per-repository scores in the JSON report.

This is a small development set, not a blind held-out benchmark. ItsDangerous supplies 75% of the questions, some questions name symbols, and related questions can target the same method. Single-line evidence anchors measure retrieval of relevant implementation locations, not complete answer support. Larger chunks have more chances to contain an anchor; equal top-k counts also do not imply equal context-token budgets. Review per-question results and add independent held-out labels before claiming generalization.

Structural context expansion and answer generation are intentionally excluded from these retrieval measurements. Recorded per-query latency excludes query embedding, model loading, and index construction; reranked latency includes the hybrid search plus reranking. The report's elapsed time includes index embeddings and query embeddings after model initialization, and is not a cold-start performance benchmark.

## Tests

```powershell
$env:TEST_DATABASE_URL = 'postgresql://codebase_qa:codebase_qa@127.0.0.1:5433/codebase_qa'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The Phase 2 tests check evidence containment, wrong-file rejection, rank-based metrics, and fixed-window boundary/overlap behavior. The PostgreSQL integration tests cover retrieval and transactional behavior. Baseline results are measurements, not expected values that tests force the implementation to achieve.

## Initial measurements

| Variant | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| naive_vector | 0.175 | 0.450 | 0.600 | 0.750 | 0.345 |
| ast_vector | 0.375 | 0.625 | 0.825 | 0.900 | 0.535 |
| ast_hybrid | 0.225 | 0.525 | 0.725 | 0.875 | 0.416 |
| ast_hybrid_reranked | 0.325 | 0.625 | 0.700 | 0.875 | 0.493 |

AST vector retrieval achieved the highest Hit@5 on this development set. Hybrid retrieval reduced it, and the passage reranker improved hybrid Hit@1 while reducing Hit@5 further. No settings or labels were tuned after seeing these results; do not generalize these small-set measurements to unseen repositories. The chat index was checked after the run and still contains its original 303 ItsDangerous chunks.

In that run, `ast_hybrid` was the query now named `ast_hybrid_original`, and the reranker ranked its pool.

## Documentation questions

`doc_questions.json` holds 15 questions answered by README and documentation files (9 for ItsDangerous, 6 for Blinker), labelled from the source before retrieval was run. `"corpus": "docs"` makes the runner index documentation sections instead of code:

```powershell
.\.venv\Scripts\python.exe evaluate.py --dataset eval/doc_questions.json --repo itsdangerous=.cache/repos/repo-3_t8kxh4 --repo blinker=.cache/repos/repo-p_4xfxwk --output eval/results/my_docs_run.json
```

| Variant | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| docs_vector | 0.600 | 0.800 | 1.000 | 1.000 | 0.743 |
| docs_hybrid | 0.600 | 0.800 | 0.867 | 0.933 | 0.713 |

This first run is saved in `results/docs.json`. The current scores are under "Splitting dotted names" below. The CLI uses `docs_hybrid` with 3 sections. "What is this project for?" was one of the three misses at 3, so the opening section of the root README is now always supplied as well. This was added after seeing the result, so it is not a clean measurement. With it, the labelled passage reached the model's context for 13 of 15 questions in that run. The misses were "Which release dropped support for Python 3.7?" and "What license is it released under?" (Blinker).

Code and documentation are searched separately. A re-run of the 40 code questions after this change gave the same top 10 for every question and variant as `results/lexical_fix.json`, and the labelled code evidence reached the context for 37 of 40 questions both before and after.

## Lexical query fix

Results in `results/lexical_fix.json`, from the same dataset hash, commits and models as the initial run.

| Variant | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| naive_vector | 0.175 | 0.450 | 0.600 | 0.750 | 0.345 |
| ast_vector | 0.375 | 0.625 | 0.825 | 0.900 | 0.535 |
| ast_hybrid_original | 0.225 | 0.525 | 0.725 | 0.875 | 0.416 |
| ast_hybrid_stopwords | 0.300 | 0.625 | 0.850 | 0.925 | 0.493 |
| ast_hybrid | 0.325 | 0.675 | 0.900 | 0.925 | 0.523 |
| ast_hybrid_reranked | 0.350 | 0.625 | 0.750 | 0.950 | 0.517 |

The first three rows match the initial run exactly, so the environment reproduced. Removing stopwords from the OR query raised hybrid Hit@5 from 0.725 to 0.850. Weighting the full-text side at 0.5 raised it to 0.900. Against `ast_vector`, `ast_hybrid` gains three questions at Hit@5 (blinker-08, itsdangerous-18, itsdangerous-28) and loses none, but trails on Hit@1 and MRR@10. Per repository, Hit@5 is 0.867 on ItsDangerous and 1.000 on Blinker.

The stopword list (`STOPWORDS` in `src/retrieval/search.py`) and the 0.5 weight (`LEXICAL_WEIGHT`) were fixed before this run, and no other weight was tried. Because this set guided the decision to fix the query, it is no longer a clean test of hybrid retrieval. Held-out questions should confirm the gain.

## Splitting dotted names

PostgreSQL's parser stores `self.sign`, `hmac.new` and `src/config.py` as single words, so a keyword search for `sign` missed `self.sign(...)`: 14 of the 21 ItsDangerous chunks containing `sign`, and 19 of the 26 containing `unsign`. The search column now splits text at every non-word character, as the query already did. Results are in `results/word_split.json` and `results/word_split_docs.json`, with the same questions, commits, models and chunks as before.

| Variant | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| naive_vector | 0.175 | 0.450 | 0.600 | 0.750 | 0.345 |
| ast_vector | 0.375 | 0.625 | 0.825 | 0.900 | 0.535 |
| ast_hybrid_original | 0.225 | 0.475 | 0.775 | 0.900 | 0.416 |
| ast_hybrid_stopwords | 0.325 | 0.650 | 0.825 | 0.950 | 0.515 |
| ast_hybrid | 0.325 | 0.675 | 0.875 | 0.950 | 0.527 |
| ast_hybrid_reranked | 0.350 | 0.625 | 0.750 | 0.950 | 0.517 |
| docs_vector | 0.600 | 0.800 | 1.000 | 1.000 | 0.743 |
| docs_hybrid | 0.600 | 0.867 | 0.867 | 0.933 | 0.733 |

For `ast_hybrid`, Hit@5 fell from 0.900 to 0.875 (itsdangerous-26 lost) and Hit@10 rose from 0.925 to 0.950 (itsdangerous-14 gained). Against `ast_vector` at Hit@5 it now gains three questions and loses one. Two ablations also fell: `ast_hybrid_original` at Hit@3 (0.525 to 0.475) and `ast_hybrid_stopwords` at Hit@5 (0.850 to 0.825). The vector rows are unchanged, as expected. No setting was tuned in response.

Documentation now has its own context budget of 8,000 characters on top of the 16,000 for code. Labelled evidence reaches the model for 36 of 40 code questions (37 before the search change; itsdangerous-08 was lost) and 14 of 15 documentation questions (13 before). Prompts for the code questions average about 12,500 characters, with a maximum of 20,100.
