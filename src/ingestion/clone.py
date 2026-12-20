"""Clone public GitHub repositories without running repository code."""
import os
import re
import subprocess
import tempfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from src.models import Repository


def normalize_url(url: str) -> str:
    match = re.fullmatch(
        r"https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?",
        url.strip(),
    )
    if not match or any(s in {".", ".."} for s in match.groups()):
        raise ValueError("Use a public https://github.com/OWNER/REPO URL.")
    return f"https://github.com/{match[1]}/{match[2]}"


def clone_repo(url: str, cache: Path) -> tuple[Repository, Path]:
    url = normalize_url(url)
    cache.mkdir(parents=True, exist_ok=True)
    target = Path(tempfile.mkdtemp(prefix="repo-", dir=cache))
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull)
    subprocess.run(
        ["git", "-c", "credential.helper=", "-c", "core.hooksPath=" + os.devnull,
         "-c", "protocol.file.allow=never", "clone", "--depth", "1",
         "--no-recurse-submodules", "--", url, str(target)],
        check=True, env=env, timeout=180, capture_output=True, text=True,
    )
    commit = subprocess.run(
        ["git", "-C", str(target), "rev-parse", "HEAD"], check=True,
        env=env, timeout=15, capture_output=True, text=True,
    ).stdout.strip()
    if not re.fullmatch(r"[a-f0-9]{40,64}", commit):
        raise ValueError("Git returned an invalid commit SHA.")
    return Repository(str(uuid5(NAMESPACE_URL, url.lower())), url, commit), target
