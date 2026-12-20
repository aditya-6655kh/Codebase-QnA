from functools import lru_cache
from pathlib import Path

from tree_sitter_language_pack import PackConfig, configure, get_parser


@lru_cache(maxsize=1)
def python_parser():
    cache = Path(__file__).resolve().parents[2] / ".cache" / "parsers"
    configure(PackConfig(cache_dir=str(cache), languages=["python"]))
    return get_parser("python")


def parse_python(source: str):
    return python_parser().parse(source.encode("utf-8"))
