"""Turn one file into retrievable pieces.

Why not just cut every N characters? Because a retrieved piece is only useful if it
is a complete idea: a whole function, a whole README section, one skill entry.
Each chunker below cuts at the natural boundaries of its file type and keeps the
line numbers, so answers can link to exact lines on GitHub.
No third-party parsers: Python uses the standard-library `ast`; JS/JSX uses a
simple top-level-statement splitter that works on formatted code.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

MAX_CHARS = 1800   # about 450 tokens: small enough to stay focused
MIN_CHARS = 250    # smaller pieces get merged with a neighbour


@dataclass
class Piece:
    text: str
    start: int | None      # 1-based line numbers (None for non-line content)
    end: int | None
    kind: str              # section | function | class | method | module | imports | declaration | block | skill
    name: str | None = None
    section: str | None = None


@dataclass
class Block:
    kind: str
    name: str | None
    start: int
    end: int
    section: str | None = None


# --------------------------------------------------------------------------
# helpers shared by all chunkers
# --------------------------------------------------------------------------
def _trim(lines: list[str], start: int, end: int) -> tuple[int, int]:
    """Drop blank lines at both ends of a 1-based inclusive range."""
    while start <= end and not lines[start - 1].strip():
        start += 1
    while end >= start and not lines[end - 1].strip():
        end -= 1
    return start, end


def _size(lines: list[str], b: Block) -> int:
    return sum(len(lines[n - 1]) + 1 for n in range(b.start, b.end + 1))


def split_range(lines: list[str], start: int, end: int, max_chars: int = MAX_CHARS) -> list[tuple[int, int]]:
    """Split a line range into windows of at most `max_chars`, preferring blank-line cuts."""
    out: list[tuple[int, int]] = []
    win_start, size, last_blank = start, 0, None
    for n in range(start, end + 1):
        line = lines[n - 1]
        size += len(line) + 1
        if not line.strip():
            last_blank = n
        if size > max_chars and n > win_start:
            cut = last_blank if (last_blank and last_blank > win_start) else n - 1
            out.append((win_start, cut))
            win_start = cut + 1
            size = sum(len(lines[k - 1]) + 1 for k in range(win_start, n + 1))
            last_blank = None
    if win_start <= end:
        out.append((win_start, end))
    trimmed = []
    for s, e in out:
        s, e = _trim(lines, s, e)
        if s <= e:
            trimmed.append((s, e))
    return trimmed


def _join_names(a: str | None, b: str | None) -> str | None:
    names = [x for x in (a, b) if x]
    return " + ".join(names) if names else None


def merge_small(blocks: list[Block], lines: list[str], min_chars: int = MIN_CHARS,
                max_chars: int = MAX_CHARS) -> list[Block]:
    """Merge neighbours when one of them is tiny and the result still fits."""
    merged: list[Block] = []
    for b in blocks:
        if merged:
            prev = merged[-1]
            sp, sb = _size(lines, prev), _size(lines, b)
            if (sp < min_chars or sb < min_chars) and (sp + sb) <= max_chars:
                merged[-1] = Block(
                    kind=prev.kind if prev.kind == b.kind else "block",
                    name=_join_names(prev.name, b.name),
                    start=prev.start, end=b.end,
                    section=prev.section if prev.section == b.section
                    else (_join_names(prev.section, b.section)),
                )
                continue
        merged.append(b)
    return merged


def _explode_oversized(blocks: list[Block], lines: list[str]) -> list[Block]:
    out: list[Block] = []
    for b in blocks:
        if _size(lines, b) <= MAX_CHARS:
            out.append(b)
            continue
        parts = split_range(lines, b.start, b.end)
        for i, (s, e) in enumerate(parts, 1):
            name = f"{b.name} (part {i})" if b.name and len(parts) > 1 else b.name
            out.append(Block(b.kind, name, s, e, b.section))
    return out


def _to_pieces(blocks: list[Block], lines: list[str]) -> list[Piece]:
    pieces = []
    for b in blocks:
        s, e = _trim(lines, b.start, b.end)
        if s <= e:
            pieces.append(Piece("\n".join(lines[s - 1:e]), s, e, b.kind, b.name, b.section))
    return pieces


def chunk_lines(text: str) -> list[Piece]:
    """Fallback: fixed-size windows cut at blank lines."""
    lines = text.splitlines()
    if not lines:
        return []
    blocks = [Block("block", None, s, e) for s, e in split_range(lines, 1, len(lines))]
    return _to_pieces(blocks, lines)


# --------------------------------------------------------------------------
# Python: one piece per top-level function or class (big classes split by method)
# --------------------------------------------------------------------------
def _attach_comments(lines: list[str], start: int) -> int:
    while start > 1 and lines[start - 2].strip().startswith("#"):
        start -= 1
    return start


def _span(node: ast.AST, lines: list[str]) -> tuple[int, int]:
    first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return _attach_comments(lines, first), node.end_lineno


def chunk_python(text: str) -> list[Piece]:
    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return chunk_lines(text)
    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    blocks: list[Block] = []
    pending: list[int] | None = None   # module-level statements between definitions

    def flush():
        nonlocal pending
        if pending:
            blocks.append(Block("module", None, pending[0], pending[1]))
        pending = None

    for node in tree.body:
        if isinstance(node, defs):
            flush()
            s, e = _span(node, lines)
            if isinstance(node, ast.ClassDef):
                size = sum(len(lines[n - 1]) + 1 for n in range(s, e + 1))
                methods = [m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
                if size > MAX_CHARS and methods:
                    first_m = min(_span(m, lines)[0] for m in methods)
                    if first_m > s:
                        blocks.append(Block("class", node.name, s, first_m - 1))
                    for m in methods:
                        ms, me = _span(m, lines)
                        blocks.append(Block("method", f"{node.name}.{m.name}", ms, me))
                    continue
                blocks.append(Block("class", node.name, s, e))
            else:
                blocks.append(Block("function", node.name, s, e))
        else:
            s = node.lineno
            if pending is None:
                pending = [s, node.end_lineno]
            else:
                pending[1] = node.end_lineno
    flush()
    blocks.sort(key=lambda b: b.start)
    blocks = merge_small(_explode_oversized(blocks, lines), lines)
    return _to_pieces(blocks, lines)


# --------------------------------------------------------------------------
# JS / JSX / TS: split where a new top-level statement starts (column 0)
# --------------------------------------------------------------------------
_JS_BOUNDARY = re.compile(
    r"^(export\s+default\s+|export\s+)?(async\s+)?(function\b|class\b|const\b|let\b|var\b)"
    r"|^export\s*\{|^export\s+default\b|^module\.exports"
)
_JS_NAME = re.compile(r"(?:function\*?|class|const|let|var)\s+([A-Za-z_$][\w$]*)")


def _is_comment(line: str) -> bool:
    s = line.strip()
    return s.startswith("//") or s.startswith("/*") or s.startswith("*")


def chunk_js(text: str) -> list[Piece]:
    lines = text.splitlines()
    if not lines:
        return []
    starts: list[tuple[int, str]] = []
    for n, line in enumerate(lines, 1):
        if not line or line[0].isspace():
            continue
        if line.startswith("import "):
            if starts and starts[-1][1] == "imports":
                continue
            starts.append((n, "imports"))
        elif _JS_BOUNDARY.match(line):
            starts.append((n, "decl"))
    if not starts:
        return chunk_lines(text)
    adjusted = []
    for n, kind in starts:                       # pull directly-preceding comments into the block
        while n > 1 and _is_comment(lines[n - 2]) and (not adjusted or n - 1 > adjusted[-1][0]):
            n -= 1
        adjusted.append((n, kind))
    blocks: list[Block] = []
    if adjusted[0][0] > 1:
        blocks.append(Block("module", None, 1, adjusted[0][0] - 1))
    for i, (s, kind) in enumerate(adjusted):
        e = adjusted[i + 1][0] - 1 if i + 1 < len(adjusted) else len(lines)
        if kind == "imports":
            blocks.append(Block("imports", None, s, e))
            continue
        head = next((l for l in lines[s - 1:e] if not _is_comment(l) and l.strip()), "")
        m = _JS_NAME.search(head)
        name = m.group(1) if m else "default export"
        body_head = "\n".join(lines[s - 1:min(e, s + 3)])
        if re.search(r"\bclass\b", head):
            k = "class"
        elif re.search(r"\bfunction\b|=>", body_head):
            k = "function"
        else:
            k = "declaration"
        blocks.append(Block(k, name, s, e))
    blocks = merge_small(_explode_oversized(blocks, lines), lines)
    if len(blocks) > 1:   # a lone import line carries almost no meaning for retrieval
        blocks = [b for b in blocks if not (b.kind == "imports" and _size(lines, b) < 150)] or blocks
    return _to_pieces(blocks, lines)


# --------------------------------------------------------------------------
# Markdown: one piece per section; headings AND **bold labels** start sections
# --------------------------------------------------------------------------
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_BOLD_LABEL = re.compile(r"^\*\*([^*]+?)\*\*\s*$")
_ITALIC_LABEL = re.compile(r"^\*([^*]+?)\*\s*$")


def chunk_markdown(text: str) -> list[Piece]:
    lines = text.splitlines()
    headings: list[tuple[int, str]] = []
    label = sub = None
    in_fence = False
    blocks: list[Block] = []
    cur_start = 1

    def path() -> str:
        # the level-1 title is left out: every chunk already carries its project/file context
        parts = [t for lvl, t in headings if lvl > 1] + [x.rstrip(":").strip() for x in (label, sub) if x]
        return " > ".join(parts)

    def close(end_line: int, section: str):
        s, e = _trim(lines, cur_start, end_line)
        if s <= e:
            blocks.append(Block("section", None, s, e, section or None))

    cur_section = ""
    for n, line in enumerate(lines, 1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        h, b, i = _HEADING.match(line), _BOLD_LABEL.match(line), _ITALIC_LABEL.match(line)
        if not (h or b or i):
            continue
        close(n - 1, cur_section)
        cur_start = n
        if h:
            level = len(h.group(1))
            headings[:] = [x for x in headings if x[0] < level] + [(level, h.group(2))]
            label = sub = None
        elif b:
            label, sub = b.group(1), None
        else:
            sub = i.group(1)
        cur_section = path()
    close(len(lines), cur_section)

    blocks = [x for x in blocks if _has_body(lines, x)]
    blocks = merge_small(_explode_oversized(blocks, lines), lines)
    return _to_pieces(blocks, lines)


def _has_body(lines: list[str], b: Block) -> bool:
    """A section that is only a heading line (no text under it) is not worth a chunk."""
    body = [l for l in lines[b.start - 1:b.end] if l.strip()]
    return len(body) > 1 or (len(body) == 1 and not (_HEADING.match(body[0]) or _BOLD_LABEL.match(body[0])))


# --------------------------------------------------------------------------
# Stack file: one piece per skill
# --------------------------------------------------------------------------
_LEVEL_TEXT = {
    "none": "none (no hands-on experience)",
    "learning": "learning (in progress, not yet proven in a finished project)",
    "working": "working (used in real projects)",
    "strong": "strong",
}


def chunk_stack_yaml(text: str) -> list[Piece]:
    import yaml
    data = yaml.safe_load(text) or {}
    pieces = []
    for s in data.get("skills", []):
        level = str(s.get("level", "none"))
        projects = ", ".join(s.get("projects") or []) or "none"
        body = (f"Skill: {s['skill']}\nLevel: {_LEVEL_TEXT.get(level, level)}\n"
                f"Projects: {projects}\nEvidence: {s.get('evidence') or 'none'}")
        pieces.append(Piece(body, None, None, "skill", s["skill"], level))
    return pieces


# --------------------------------------------------------------------------
# dispatcher
# --------------------------------------------------------------------------
JS_EXTS = {".js", ".jsx", ".mjs", ".ts", ".tsx"}


def chunk_file(rel_path: str, text: str) -> list[Piece]:
    ext = "." + rel_path.rsplit(".", 1)[-1].lower() if "." in rel_path.rsplit("/", 1)[-1] else ""
    if ext == ".py":
        return chunk_python(text)
    if ext in JS_EXTS:
        return chunk_js(text)
    if ext == ".md":
        return chunk_markdown(text)
    return chunk_lines(text)
