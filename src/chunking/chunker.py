"""Tree-sitter semantic chunks with original, inclusive source line spans."""
import hashlib
import json
from bisect import bisect_right

from src.chunking.parser import parse_python
from src.models import CodeChunk


def chunk_python(repo_id: str, file_path: str, source: str,
                 short_class_lines: int = 60) -> list[CodeChunk]:
    parts = source.split("\n")
    lines = [part + "\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
    source_bytes = source.encode("utf-8")
    line_starts = [0] + [index + 1 for index, byte in enumerate(source_bytes) if byte == 10]
    tree = parse_python(source)
    chunks = []

    def emit(start, end, kind, symbol=None, parent=None):
        content = "".join(lines[start - 1:end])
        if not content.strip():
            return
        identity = json.dumps([repo_id, file_path, kind, symbol, start, end, content],
                              ensure_ascii=False).encode("utf-8")
        chunks.append(CodeChunk(hashlib.sha256(identity).hexdigest(), repo_id,
                                file_path, "python", kind, symbol, parent,
                                start, end, content))

    def start_line(node):
        # 0.26.0 Point.row/column accessors can corrupt reference counts (#500).
        # Derive exact 1-based lines from UTF-8 byte offsets without creating Points.
        return bisect_right(line_starts, node.start_byte)

    def end_line(node):
        # End bytes are exclusive; the last included byte determines the final line.
        return bisect_right(line_starts, max(node.start_byte, node.end_byte - 1))

    def definition(node):
        return (node.child_by_field_name("definition")
                if node.type == "decorated_definition" else node)

    def visit(node, parent=None, inside_class=False):
        original = node
        node = definition(node)
        if node is None:
            return
        start, end = start_line(original), end_line(original)
        if node.type not in {"class_definition", "function_definition"}:
            emit(start, end, "module" if parent is None else "fallback", parent=parent)
            return
        name_node = node.child_by_field_name("name")
        name = name_node.text.decode("utf-8")
        symbol = f"{parent}.{name}" if parent else name
        if node.type == "function_definition":
            emit(start, end, "method" if inside_class else "function", symbol, parent)
            return  # Nested functions remain inside their enclosing function chunk.
        body = node.child_by_field_name("body")
        if end - start + 1 <= short_class_lines or body is None:
            emit(start, end, "class", symbol, parent)
            return
        # Store the contiguous class header as structural context, not the whole class.
        first = body.named_children[0] if body.named_children else None
        header_end = start_line(first) - 1 if first else end
        emit(start, max(start, header_end), "class", symbol, parent)
        for child in body.named_children:
            visit(child, symbol, True)

    if tree.root_node.has_error:
        # Keep a truthful source span for malformed Python; never invent AST metadata.
        emit(1, len(lines), "fallback")
    else:
        for node in tree.root_node.named_children:
            visit(node)
    return chunks
