"""Heading-based chunks for README and documentation files, with original line spans."""
import hashlib
import json
import re
from pathlib import PurePosixPath

from src.models import CodeChunk

MAX_CHARS = 1500
MARKDOWN = {".md", ".markdown"}
FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)$")
ATX = re.compile(r" {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
SETEXT = re.compile(r" {0,3}(=+|-+)[ \t]*$")
ADORNMENT = re.compile(r"([!-/:-@\[-`{-~])\1+[ \t]*$")


def fenced_lines(lines):
    """Indexes of lines inside or delimiting Markdown code fences."""
    inside, fence = set(), None
    for i, line in enumerate(lines):
        match = FENCE.match(line)
        if fence is None:
            if match and not (match[1][0] == "`" and "`" in match[2]):
                fence = match[1]
                inside.add(i)
        else:
            inside.add(i)
            if match and match[1].startswith(fence) and not match[2].strip():
                fence = None
    return inside


def markdown_headings(lines, fenced):
    """Yield (start, first body line, level, title) with 0-based line indexes."""
    first = 0
    if lines and lines[0].rstrip() == "---":  # YAML front matter is not a heading.
        first = next((i + 1 for i, line in enumerate(lines[1:], 1) if line.rstrip() == "---"), 0)
    for i in range(first, len(lines)):
        if i in fenced:
            continue
        match = ATX.match(lines[i])
        if match:
            yield i, i + 1, len(match[1]), (match[2] or "").strip()
            continue
        match = SETEXT.match(lines[i])
        if (match and i > first and i - 1 not in fenced and lines[i - 1].strip()
                and not re.match(r"\s{4}|\s*([|>#*+-]|\d+[.)](\s|$))", lines[i - 1])
                and (i - 1 == first or not lines[i - 2].strip())):
            yield i - 1, i + 1, 1 if match[1][0] == "=" else 2, lines[i - 1].strip()


def rst_headings(lines):
    """Yield headings like markdown_headings; levels follow first use of each style."""
    styles, i = [], 0
    while i + 1 < len(lines):
        title, under = lines[i].rstrip(), ADORNMENT.match(lines[i + 1])
        width = len(lines[i + 1].rstrip())
        if not title.strip() or not under or ADORNMENT.match(title) or width < min(len(title.strip()), 4):
            i += 1
            continue
        over = i > 0 and lines[i - 1].rstrip() == lines[i + 1].rstrip()
        if title[0].isspace() and not over:
            i += 1
            continue
        style = (under[1], over)
        if style not in styles:
            styles.append(style)
        yield i - over, i + 2, styles.index(style) + 1, title.strip()
        i += 2


def pack(lines, start, end, fenced):
    """Split [start, end) near MAX_CHARS, preferring breaks between top-level blocks."""
    blocks, begin = [], start
    for i in range(start + 1, end):
        if (not lines[i - 1].strip() and lines[i].strip() and not lines[i][0].isspace()
                and not (i in fenced and i - 1 in fenced)):
            blocks.append((begin, i))
            begin = i
    blocks.append((begin, end))
    pieces = []
    for begin, stop in blocks:
        size = sum(map(len, lines[begin:stop]))
        # A block that is too long by itself is divided between lines.
        units = [(begin, stop)] if size <= MAX_CHARS else [(i, i + 1) for i in range(begin, stop)]
        for a, b in units:
            if pieces and sum(map(len, lines[pieces[-1][0]:b])) <= MAX_CHARS:
                pieces[-1] = (pieces[-1][0], b)
            else:
                pieces.append((a, b))
    return pieces


def chunk_document(repo_id: str, file_path: str, source: str) -> list[CodeChunk]:
    parts = source.split("\n")
    lines = [part + "\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
    suffix = PurePosixPath(file_path).suffix.lower()
    plain = [line.rstrip("\r\n") for line in lines]
    if suffix in MARKDOWN:
        language, fenced = "markdown", fenced_lines(plain)
        headings = list(markdown_headings(plain, fenced))
    else:
        language, fenced = "rst" if suffix == ".rst" else "text", set()
        headings = list(rst_headings(plain))

    sections, trail, pending = [], [], None
    if headings and headings[0][0] > 0:
        # A short preamble (a directive, a logo) joins the first section.
        if len("".join(lines[:headings[0][0]]).strip()) < 300:
            pending = 0
        else:
            sections.append((0, headings[0][0], None, None))
    if not headings:
        sections.append((0, len(lines), None, None))
    for index, (start, body, level, title) in enumerate(headings):
        following = headings[index + 1] if index + 1 < len(headings) else None
        end = following[0] if following else len(lines)
        trail = [entry for entry in trail if entry[0] < level]
        parent = " > ".join(t for _, t in trail) or None
        trail.append((level, title))
        start = start if pending is None else pending
        pending = None
        if following and following[2] > level and not "".join(lines[body:end]).strip():
            pending = start  # A bare heading joins its first subsection.
            continue
        sections.append((start, end, " > ".join(t for _, t in trail) or None, parent))

    chunks = []
    for start, end, symbol, parent in sections:
        for a, b in pack(lines, start, end, fenced):
            while b > a and not lines[b - 1].strip():
                b -= 1
            while a < b and not lines[a].strip():
                a += 1
            if a == b:
                continue
            content = "".join(lines[a:b])
            identity = json.dumps([repo_id, file_path, "section", symbol, a + 1, b, content],
                                  ensure_ascii=False).encode("utf-8")
            chunks.append(CodeChunk(hashlib.sha256(identity).hexdigest(), repo_id, file_path,
                                    language, "section", symbol, parent, a + 1, b, content))
    return chunks


def embedding_text(chunk: CodeChunk) -> str:
    """Give documentation its heading path; code is embedded exactly as written."""
    if chunk.chunk_type == "section" and chunk.symbol_name:
        return chunk.symbol_name + "\n" + chunk.content
    return chunk.content
