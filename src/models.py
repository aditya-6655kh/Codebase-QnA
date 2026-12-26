from dataclasses import dataclass
from typing import Literal

ChunkType = Literal["function", "method", "class", "module", "fallback", "section"]


@dataclass(frozen=True)
class CodeChunk:
    chunk_id: str
    repo_id: str
    file_path: str
    language: str
    chunk_type: ChunkType
    symbol_name: str | None
    parent_symbol: str | None
    start_line: int
    end_line: int
    content: str


@dataclass(frozen=True)
class SearchHit:
    chunk: CodeChunk
    vector_rank: int | None = None
    lexical_rank: int | None = None
    rrf_score: float = 0.0


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    commit_sha: str


@dataclass(frozen=True)
class Repository:
    id: str
    github_url: str
    commit_sha: str
