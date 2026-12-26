import os
import stat
from pathlib import Path, PurePosixPath

SKIP_DIRS = {
    ".git", ".venv", "node_modules", "__pycache__", "site-packages",
    ".tox", ".mypy_cache", ".pytest_cache",
}
# Generated or third-party at the repository root; deeper down, usually real source.
ROOT_SKIP_DIRS = {"build", "dist", "vendor"}
LOCKFILES = {"poetry.lock", "uv.lock", "Pipfile.lock", "package-lock.json",
             "yarn.lock", "pnpm-lock.yaml"}
MAX_FILE_BYTES = 256 * 1024
DOC_SUFFIXES = {".md", ".markdown", ".rst"}
# Recognized without a documentation suffix: README, LICENSE.txt, CHANGES, ...
DOC_NAMES = {"readme", "contributing", "changes", "changelog", "history", "news",
             "install", "faq", "license", "licence", "copying"}


def is_python(path: str) -> bool:
    return PurePosixPath(path).suffix == ".py"


def is_document(path: str) -> bool:
    file = PurePosixPath(path)
    folders = {part.lower() for part in file.parts[:-1]}
    stem, suffix = file.stem.lower(), file.suffix.lower()
    # Forms for filing issues and PRs say nothing about the project itself.
    if "issue_template" in folders or stem == "pull_request_template":
        return False
    if suffix in DOC_SUFFIXES:
        return True
    if suffix == ".txt" and folders & {"doc", "docs"}:
        return not stem.startswith("requirements")
    return suffix in {"", ".txt"} and stem in DOC_NAMES


def python_files(root: Path, max_bytes: int = MAX_FILE_BYTES, skipped: set | None = None):
    return text_files(root, is_python, max_bytes, skipped)


def doc_files(root: Path, max_bytes: int = MAX_FILE_BYTES, skipped: set | None = None):
    return text_files(root, is_document, max_bytes, skipped)


def text_files(root: Path, wanted, max_bytes: int = MAX_FILE_BYTES, skipped: set | None = None):
    """Yield sorted relative paths and original UTF-8 source; never follow links.

    Folders left out by a guess (build, a virtualenv, ...) are added to `skipped`.
    """
    root = Path(os.path.abspath(root))
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS
                         and not os.path.islink(os.path.join(directory, d))
                         and not os.path.isjunction(os.path.join(directory, d)))
        for name in list(dirs):
            folder = os.path.join(directory, name)
            if ((name in ROOT_SKIP_DIRS and Path(directory) == root)
                    or os.path.isfile(os.path.join(folder, "pyvenv.cfg"))):
                dirs.remove(name)
                if skipped is not None:
                    skipped.add(Path(folder).relative_to(root).as_posix())
        for name in sorted(names):
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if name in LOCKFILES or not wanted(relative) or os.path.islink(path):
                continue
            try:
                with path.open("rb") as handle:
                    metadata = os.fstat(handle.fileno())
                    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > max_bytes:
                        continue
                    data = handle.read(max_bytes + 1)
                if len(data) > max_bytes or b"\0" in data:
                    continue
                source = data.decode("utf-8-sig")
            except (OSError, UnicodeDecodeError):
                continue
            if source.strip():
                yield relative, source
