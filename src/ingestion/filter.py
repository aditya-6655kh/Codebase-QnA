import os
import stat
from pathlib import Path

SKIP_DIRS = {
    ".git", ".venv", "venv", "env", "node_modules", "__pycache__",
    ".tox", ".mypy_cache", ".pytest_cache", "build", "dist", "vendor",
}
LOCKFILES = {"poetry.lock", "uv.lock", "Pipfile.lock", "package-lock.json",
             "yarn.lock", "pnpm-lock.yaml"}
MAX_FILE_BYTES = 256 * 1024


def python_files(root: Path, max_bytes: int = MAX_FILE_BYTES):
    """Yield sorted relative paths and original UTF-8 source; never follow links."""
    root = Path(os.path.abspath(root))
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS
                         and not os.path.islink(os.path.join(directory, d))
                         and not os.path.isjunction(os.path.join(directory, d)))
        for name in sorted(names):
            path = Path(directory) / name
            if name in LOCKFILES or path.suffix != ".py" or os.path.islink(path):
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
                yield path.relative_to(root).as_posix(), source
