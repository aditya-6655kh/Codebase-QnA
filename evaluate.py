"""Phase 2 CLI. Run with python evaluate.py --help. Never writes the chat index."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from src.config import load_env
from src.models import CodeChunk, Repository
from src.ingestion.filter import doc_files, python_files
from src.chunking.chunker import chunk_python
from src.chunking.documents import chunk_document, embedding_text
from src.database import connection, replace_repository, as_chunk, CHUNK_COLUMNS
from src.retrieval.embedder import Embedder, MODEL_NAME
from src.retrieval.search import search, LEXICAL_WEIGHT, STOPWORDS
from src.evaluation.metrics import score, summarize

RERANKER = 'cross-encoder/ms-marco-MiniLM-L6-v2'


def windows(repo_id, path, source, size=50, overlap=10):
    if not 0 <= overlap < size:
        raise ValueError('Require 0 <= overlap < window size')
    parts = source.split('\n')
    lines = [p + '\n' for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
    result = []
    for start in range(0, len(lines), size - overlap):
        end = min(start + size, len(lines))
        content = ''.join(lines[start:end])
        if content.strip():
            key = hashlib.sha256(json.dumps([repo_id, path, start, end, content]).encode()).hexdigest()
            result.append(CodeChunk(key, repo_id, path, 'python', 'fallback', None, None,
                                    start + 1, end, content))
        if end == len(lines):
            break
    return result


def verify_corpus(spec, root, questions, read_files=python_files):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
    if git('rev-parse', 'HEAD') != spec['commit_sha']:
        raise ValueError(f"Wrong commit for {spec['name']}")
    if git('status', '--porcelain', '--untracked-files=all'):
        raise ValueError(f"Evaluation requires a clean clone: {root}")
    files = dict(read_files(root))
    for q in questions:
        if not q['question'].strip() or not q['evidence']:
            raise ValueError('Empty question or evidence')
        for e in q['evidence']:
            source = files.get(e['file_path'])
            if source is None or not 1 <= e['start_line'] <= e['end_line'] <= len(source.split('\n')):
                raise ValueError(f"Invalid evidence in {q['id']}")
            excerpt = '\n'.join(source.split('\n')[e['start_line']-1:e['end_line']])
            if excerpt != e['text']:
                raise ValueError(f"Evidence text drift in {q['id']}")
    return files


def run(args):
    load_env()
    dataset_bytes = args.dataset.read_bytes()
    data = json.loads(dataset_bytes)
    if data['schema_version'] != 1:
        raise ValueError('Unsupported dataset schema')
    questions = data['questions']
    if len({q['id'] for q in questions}) != len(questions) or not questions:
        raise ValueError('Question IDs must be unique and nonempty')
    roots = dict(item.split('=', 1) for item in args.repo)
    specs = {r['name']: r for r in data['repositories']}
    if set(roots) != set(specs) or any(q['repo'] not in specs for q in questions):
        raise ValueError('Supply one --repo NAME=PATH for every dataset repository')
    corpus = data.get('corpus', 'code')
    if corpus not in ('code', 'docs'):
        raise ValueError('Unsupported dataset corpus')
    corpora = {name: verify_corpus(spec, Path(roots[name]), [q for q in questions if q['repo']==name],
                                   doc_files if corpus == 'docs' else python_files)
               for name, spec in specs.items()}
    embedder = Embedder(os.environ.get('EMBEDDING_DEVICE', 'auto'), os.environ.get('EMBEDDING_CACHE', '.cache/models'))
    reranker = None
    if corpus == 'code':
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder(RERANKER, device=embedder.device, cache_folder='.cache/models',
                               max_length=512, trust_remote_code=False)
    rows, counts = [], {}
    started = time.perf_counter()
    with connection(os.environ['DATABASE_URL']) as conn:
        # Explicit pg_temp resolution, no public DELETE/INSERT or schema changes.
        conn.execute('CREATE TEMP TABLE repositories (LIKE public.repositories INCLUDING ALL)')
        conn.execute('CREATE TEMP TABLE code_chunks (LIKE public.code_chunks INCLUDING ALL)')
        conn.execute('SET search_path TO pg_temp, public')
        for name, spec in specs.items():
            repo = Repository(spec['id'], spec['url'], spec['commit_sha'])
            subset = [q for q in questions if q['repo'] == name]
            queries = {q['id']: embedder.query(q['question']) for q in subset}
            for strategy in (('docs',) if corpus == 'docs' else ('naive', 'ast')):
                chunks = []
                for path, source in corpora[name].items():
                    if strategy == 'naive':
                        chunks.extend(windows(repo.id, path, source, args.window_lines, args.overlap_lines))
                    else:
                        chunks.extend((chunk_document if strategy == 'docs' else chunk_python)(repo.id, path, source))
                counts[f'{name}/{strategy}'] = len(chunks)
                print(f'{name}: embedding {len(chunks)} {strategy} chunks', flush=True)
                replace_repository(conn, repo, chunks, embedder.documents([embedding_text(c) for c in chunks]))
                conn.execute('ANALYZE code_chunks')
                for q in subset:
                    tick = time.perf_counter()
                    vector = [as_chunk(r) for r in conn.execute(
                        'SELECT '+CHUNK_COLUMNS+' FROM code_chunks WHERE repo_id=%s '
                        'ORDER BY embedding <=> %s, id LIMIT %s',
                        (repo.id, queries[q['id']], args.candidates)).fetchall()]
                    variants = [(strategy+'_vector', vector, time.perf_counter()-tick)]
                    if strategy == 'docs':
                        tick = time.perf_counter()
                        ranked = [h.chunk for h in search(conn, repo.id, q['question'], queries[q['id']],
                                                         args.candidates, args.candidates, docs=True)]
                        variants.append(('docs_hybrid', ranked, time.perf_counter()-tick))
                    if strategy == 'ast':
                        # Ablations: the original query (every word ORed, equal weights),
                        # stopwords removed only, then the current default (also weighted).
                        for variant, settings in (
                                ('ast_hybrid_original', {'drop_stopwords': False, 'lexical_weight': 1.0}),
                                ('ast_hybrid_stopwords', {'drop_stopwords': True, 'lexical_weight': 1.0})):
                            tick = time.perf_counter()
                            ranked = [h.chunk for h in search(conn, repo.id, q['question'], queries[q['id']],
                                                             args.candidates, args.candidates, **settings)]
                            variants.append((variant, ranked, time.perf_counter()-tick))
                        tick = time.perf_counter()
                        hybrid = [h.chunk for h in search(conn, repo.id, q['question'], queries[q['id']],
                                                         args.candidates, args.candidates)]
                        hybrid_seconds = time.perf_counter()-tick
                        variants.append(('ast_hybrid', hybrid, hybrid_seconds))
                        tick = time.perf_counter()
                        scores = reranker.predict([(q['question'], c.content) for c in hybrid],
                                                  batch_size=8, show_progress_bar=False)
                        reranked = [c for _, c in sorted(zip(scores, hybrid), key=lambda pair: (-float(pair[0]), pair[1].chunk_id))]
                        variants.append(('ast_hybrid_reranked', reranked, hybrid_seconds+time.perf_counter()-tick))
                    for variant, ranked, seconds in variants:
                        rows.append({'question_id': q['id'], 'repo': name, 'variant': variant,
                                     'metrics': score(ranked, q['evidence']), 'retrieval_seconds': seconds,
                                     'top10': [asdict(c) for c in ranked[:10]]})
                    print(f"  {strategy}: {q['id']}", flush=True)
    report = {'created_at': datetime.now(timezone.utc).isoformat(),
              'dataset_sha256': hashlib.sha256(dataset_bytes).hexdigest(),
              'repositories': data['repositories'], 'question_count': len(questions), 'chunk_counts': counts,
              'configuration': {'embedding': MODEL_NAME, 'corpus': corpus, 'reranker': RERANKER if reranker else None, 'device': embedder.device,
                  'candidates': args.candidates, 'window_lines': args.window_lines, 'overlap_lines': args.overlap_lines,
                  'reranker_max_length': 512, 'rrf_constant': 60,
                  'lexical_weight': LEXICAL_WEIGHT, 'stopword_count': len(STOPWORDS),
                  'packages': {p: version(p) for p in ('torch','sentence-transformers','tree-sitter','tree-sitter-language-pack')},
                  'embedding_revision': getattr(embedder.model[0].auto_model.config, '_commit_hash', None),
                  'reranker_revision': getattr(reranker.model.config, '_commit_hash', None) if reranker else None},
              'elapsed_seconds': time.perf_counter()-started, 'summary': summarize(rows),
              'by_repository': {name: summarize([r for r in rows if r['repo']==name]) for name in specs}, 'results': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    table = ['| Variant | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 |', '|---|---:|---:|---:|---:|---:|']
    for name, metrics in report['summary'].items():
        table.append('| '+name+' | '+' | '.join(f'{metrics[k]:.3f}' for k in ('hit@1','hit@3','hit@5','hit@10','mrr@10'))+' |')
    args.output.with_suffix('.md').write_text('\n'.join(table)+'\n', encoding='utf-8')
    print('\n'.join(table))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=Path('eval/questions.json'))
    p.add_argument('--repo', action='append', required=True, help='NAME=path to clean clone at labeled commit')
    p.add_argument('--output', type=Path, default=Path('eval/results/baseline.json'))
    p.add_argument('--candidates', type=int, default=30)
    p.add_argument('--window-lines', type=int, default=50)
    p.add_argument('--overlap-lines', type=int, default=10)
    args = p.parse_args()
    if args.candidates < 10 or not 0 <= args.overlap_lines < args.window_lines:
        p.error('Need candidates >= 10 and 0 <= overlap < window size')
    run(args)


if __name__ == '__main__':
    main()
