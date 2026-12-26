import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def make_parser():
    parser = argparse.ArgumentParser(description="Phase 1: public Python repository Q&A")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-db", help="Create the approved Postgres/pgvector schema")
    index = sub.add_parser("index", help="Clone and index a public GitHub repository")
    index.add_argument("url")
    index.add_argument("--cache-dir", type=Path, default=Path(".cache/repos"))
    index.add_argument("--max-file-bytes", type=int, default=256 * 1024)
    for command in ("ask", "chat", "questions"):
        p = sub.add_parser(command, help={"ask": "Answer one question", "chat": "Interactive multi-turn Q&A",
                                         "questions": "Run a terminal question list (not an eval harness)"}[command])
        p.add_argument("--repo-id")
        p.add_argument("--top-k", type=int, default=6, help="Code chunks to supply; up to 3 docs sections are added")
        if command == "ask":
            p.add_argument("question")
        if command == "questions":
            p.add_argument("file", type=Path, help="One question per nonblank line; independent by default")
            p.add_argument("--follow-ups", action="store_true")
            p.add_argument("--output", type=Path, help="Write the actual answer/citation transcript as JSON")
    return parser


def run(args):
    from src.database import connection, get_repository, init_database, replace_repository

    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        raise ValueError("Set DATABASE_URL in your shell (see .env.example).")
    if args.command == "init-db":
        init_database(dsn)
        print("Database schema ready.")
        return 0
    from src.retrieval.embedder import Embedder

    device = os.environ.get("EMBEDDING_DEVICE", "auto")
    cache = os.environ.get("EMBEDDING_CACHE", ".cache/models")
    if args.command == "index":
        from src.chunking.chunker import chunk_python
        from src.chunking.documents import chunk_document, embedding_text
        from src.ingestion.clone import clone_repo
        from src.ingestion.filter import doc_files, python_files

        if args.max_file_bytes < 1:
            raise ValueError("--max-file-bytes must be positive.")
        # Check the database first, before any clone/model download.
        with connection(dsn) as conn:
            conn.execute("SELECT 1 FROM code_chunks LIMIT 1")
        repo, root = clone_repo(args.url, args.cache_dir)
        chunks, count, doc_count, skipped = [], 0, 0, set()
        for path, source in python_files(root, args.max_file_bytes, skipped):
            chunks.extend(chunk_python(repo.id, path, source))
            count += 1
        if skipped:
            print("Skipped as generated or third-party: " + ", ".join(sorted(skipped)), flush=True)
        if not chunks:
            raise ValueError("No eligible Python source was found; existing index was preserved.")
        code_chunks = len(chunks)
        for path, source in doc_files(root, args.max_file_bytes):
            chunks.extend(chunk_document(repo.id, path, source))
            doc_count += 1
        print(f"Parsed {count} Python files into {code_chunks} chunks and {doc_count} documentation files "
              f"into {len(chunks) - code_chunks} sections at {repo.commit_sha}.", flush=True)
        embedder = Embedder(device, cache)
        print(f"Embedding on {embedder.device}...", flush=True)
        vectors = embedder.documents([embedding_text(c) for c in chunks])
        with connection(dsn) as conn:
            replace_repository(conn, repo, chunks, vectors)
        print(f"Indexed repository {repo.id}\nClone: {root}")
        return 0

    from dataclasses import asdict
    from src.answer import answer_question
    from src.llm import HostedLLM

    if not 1 <= args.top_k <= 30:
        raise ValueError("--top-k must be between 1 and 30.")
    llm = HostedLLM.from_env()
    with connection(dsn) as conn:
        repo = get_repository(conn, args.repo_id)
    embedder = Embedder(device, cache)
    history, transcript = [], []

    def answer(question, remember=False):
        with connection(dsn) as conn:
            result = answer_question(conn, repo, question, embedder, llm,
                                     history if remember else [], args.top_k)
        print(result.text, flush=True)
        transcript.append({"question": question, "standalone_query": result.standalone_query,
                           "answer": result.text, "citations": [asdict(c) for c in result.citations],
                           "repository": asdict(repo)})
        if remember:
            history.append((question, result.text))
            del history[:-4]

    if args.command == "ask":
        answer(args.question)
    elif args.command == "questions":
        questions = [q.strip() for q in args.file.read_text(encoding="utf-8-sig").splitlines()
                     if q.strip() and not q.lstrip().startswith("#")]
        if not questions:
            raise ValueError("Question file is empty.")
        if args.output:
            # Fail now, not after paying for every answer. Appending never truncates.
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.open("a", encoding="utf-8").close()
        failed = 0
        try:
            for index, question in enumerate(questions, 1):
                print(f"\n[{index}/{len(questions)}] {question}", flush=True)
                try:
                    answer(question, args.follow_ups)
                except ValueError as exc:
                    failed += 1
                    print(f"Error: {exc}", file=sys.stderr, flush=True)
                    transcript.append({"question": question, "standalone_query": None, "answer": None,
                                       "citations": [], "repository": asdict(repo), "error": str(exc)})
        finally:
            if args.output:
                args.output.write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
        if failed:
            print(f"{failed} of {len(questions)} questions failed.", file=sys.stderr)
            return 1
    else:
        print("Ask about the repository. Type /exit to quit, /clear to reset history.")
        while True:
            try:
                question = input("\nYou> ").strip()
            except EOFError:
                break
            if question == "/exit":
                break
            if question == "/clear":
                history.clear()
                continue
            if question:
                try:
                    answer(question, True)
                except ValueError as exc:
                    print(f"Error: {exc}", file=sys.stderr)
    return 0


def main(argv=None):
    # Windows redirected output otherwise uses the legacy ANSI code page.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = make_parser().parse_args(argv)
    try:
        from src.config import load_env
        load_env()
        return run(args)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # Avoid logging DSNs/API payloads; expose the class for diagnosis.
        print(f"Error ({type(exc).__name__}): operation failed. Check database/model configuration.", file=sys.stderr)
        return 1
