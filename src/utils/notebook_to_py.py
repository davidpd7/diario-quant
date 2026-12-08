#!/usr/bin/env python3
"""
notebook_to_py.py

Convert a Jupyter Notebook (.ipynb) into a clean, runnable Python script (.py),
rendering Markdown cells as triple-double-quoted (\"\"\") docstrings.

Features:
    - Renders Markdown and raw cells as \"\"\" string literals (default), or as
      `#` comment blocks with `--md-style comment`. Literals always use \"\"\"
      delimiters and always compile:
        * plain text                -> \"\"\" ... \"\"\"
        * text with backslashes     -> r\"\"\" ... \"\"\"  (LaTeX/paths stay exact)
        * text containing \"\"\"       -> \"\"\" ... \"\"\"   with \\ and " escaped
      The first Markdown cell becomes the real module docstring.
    - Scrubs embedded base64 images from Markdown to prevent file bloat.
    - Comments out IPython line magics (`%timeit`, `!pip`, `files = !ls`) and
      cell magics (`%%bash`). Detection is bracket- and string-aware, so
      continuation lines such as `    != other)` and `%(name)s` lines inside
      multi-line strings are left untouched.
    - Keeps the Python body of `%%time` / `%%timeit` / `%%capture` cells.
    - Hoists `from __future__ import ...` to the top of the script (after the
      module docstring) so the result compiles.
    - Validates the generated script with `ast.parse` and warns (or fails with
      `--strict`) if it is not valid Python.
    - Supports Jupytext-style `# %%` cell markers for interactive IDE execution.

Usage:
    python notebook_to_py.py notebook.ipynb
    python notebook_to_py.py notebook.ipynb -o script.py
    python notebook_to_py.py notebook.ipynb -o -            # write to stdout
    python notebook_to_py.py notebook.ipynb --cell-markers
    python notebook_to_py.py notebook.ipynb --md-style comment
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Inline base64 images in Markdown: ![alt](data:image/png;base64,....)
MD_DATA_URI_RE = re.compile(r"!\[([^\]]*)\]\(\s*data:[^)]*\)")
# Inline base64 images in raw HTML inside Markdown: <img src="data:...">
HTML_DATA_IMG_RE = re.compile(
    r"<img\b[^>]*\bsrc\s*=\s*([\"'])data:.*?\1[^>]*>", re.IGNORECASE | re.DOTALL
)

# Single-line IPython magics (%timeit x) and shell commands (!pip install x)
LINE_MAGIC_RE = re.compile(r"^(\s*)([%!]\S.*)$")
# Assignment from a magic/shell command: files = !ls   |   t = %timeit -o f()
ASSIGN_MAGIC_RE = re.compile(
    r"^(\s*)([A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_][\w.]*)*\s*=\s*[%!]\S.*)$"
)
# Cell-wide IPython magics (%%bash, %%capture, %%writefile)
CELL_MAGIC_RE = re.compile(r"^\s*%%(\w+)")
# Cell magics whose body is ordinary Python. Only the magic line is commented.
PY_BODY_CELL_MAGICS = frozenset({"time", "timeit", "capture", "prun", "debug"})

# Single-line `from __future__ import a, b` (optionally with a trailing comment)
FUTURE_IMPORT_RE = re.compile(r"^from\s+__future__\s+import\s+[\w\s,]+?\s*(?:#.*)?$")

DOCSTRING_QUOTE = '"""'

MarkdownStyle = Literal["docstring", "comment", "ignore"]
DEFAULT_MD_STYLE: MarkdownStyle = "docstring"


class NotebookFormatError(ValueError):
    """Raised when the JSON is valid but does not look like a supported notebook."""


@dataclass
class ConversionStats:
    total_cells: int = 0
    code_cells: int = 0
    markdown_cells: int = 0
    raw_cells: int = 0
    skipped_empty: int = 0
    skipped_text: int = 0        # markdown/raw cells dropped by --md-style ignore
    skipped_other: int = 0       # malformed or unknown cell types
    commented_magics: int = 0
    hoisted_futures: int = 0


# ---------------------------------------------------------------------------
# Text & formatting helpers
# ---------------------------------------------------------------------------

def _join(value: Any) -> str:
    """nbformat allows multiline fields as either a str or a list[str]."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(str(v) for v in value)
    return str(value)


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _clean_markdown(text: str) -> str:
    """Normalize newlines and replace embedded base64 images with placeholders."""
    text = _normalize_newlines(text)
    text = MD_DATA_URI_RE.sub(
        lambda m: f"[image: {m.group(1)}]" if m.group(1) else "", text
    )
    text = HTML_DATA_IMG_RE.sub("", text)
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def _to_docstring(text: str) -> str:
    """
    Render text as a \"\"\"-delimited literal whose runtime value is exactly
    "\\n" + text + "\\n" and which always compiles.

      1. No \"\"\" in text, no backslashes -> \"\"\" ... \"\"\"
      2. No \"\"\" in text, backslashes    -> r\"\"\" ... \"\"\"   (byte-exact LaTeX/paths)
      3. Text contains \"\"\"              -> \"\"\" ... \"\"\"   with \\ and " escaped

    The newlines after the opening and before the closing delimiter guarantee
    that a trailing quote or backslash in `text` never touches the delimiter.
    """
    q = DOCSTRING_QUOTE
    if q not in text:
        prefix = "r" if "\\" in text else ""
        return f"{prefix}{q}\n{text}\n{q}"

    # Rare case: the Markdown itself contains """. A raw string cannot express
    # this, so use a normal string and escape every backslash and double quote.
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f"{q}\n{escaped}\n{q}"


def _format_markdown(text: str, style: MarkdownStyle) -> str:
    """Format cleaned Markdown as a \"\"\" docstring or as `#` comments."""
    if style == "docstring":
        return _to_docstring(text)
    return "\n".join(f"# {line}" if line else "#" for line in text.split("\n"))


# ---------------------------------------------------------------------------
# Lightweight lexical scanner (bracket / string / continuation state)
# ---------------------------------------------------------------------------

@dataclass
class _ScanState:
    depth: int = 0                       # open (), [], {} count
    string_delim: Optional[str] = None   # ', ", ''' or """ when inside a string
    continuation: bool = False           # previous line ended with a backslash

    @property
    def at_statement_start(self) -> bool:
        return self.depth == 0 and self.string_delim is None and not self.continuation


def _scan_line(line: str, state: _ScanState) -> None:
    """
    Advance `state` over one physical line of Python. This is deliberately
    simpler than `tokenize` because `tokenize` rejects IPython syntax. It is
    enough to know whether the next line starts a new statement.
    """
    i, n = 0, len(line)
    state.continuation = False
    escaped_eol = False

    while i < n:
        ch = line[i]

        if state.string_delim:
            if ch == "\\":
                if i == n - 1:
                    escaped_eol = True
                i += 2  # skip escaped char (also correct for raw strings' quotes)
                continue
            if line.startswith(state.string_delim, i):
                i += len(state.string_delim)
                state.string_delim = None
                continue
            i += 1
            continue

        if ch == "#":
            break
        if ch in "\"'":
            triple = ch * 3
            if line.startswith(triple, i):
                state.string_delim, i = triple, i + 3
            else:
                state.string_delim, i = ch, i + 1
            continue
        if ch in "([{":
            state.depth += 1
        elif ch in ")]}":
            state.depth = max(0, state.depth - 1)
        elif ch == "\\" and i == n - 1:
            state.continuation = True
        i += 1

    # Single-quoted strings cannot span lines unless the newline is escaped.
    if state.string_delim in ("'", '"') and not escaped_eol:
        state.string_delim = None


# ---------------------------------------------------------------------------
# Code sanitization
# ---------------------------------------------------------------------------

def _comment_magic(indent: str, stmt: str) -> str:
    # An indented magic may be the only statement in its block. A comment alone
    # would leave an empty block (IndentationError), so emit `pass` there.
    if indent:
        return f"{indent}pass  # [magic] {stmt}"
    return f"# [magic] {stmt}"


def _sanitize_code(source: str, comment_magics: bool = True) -> tuple[str, int, list[str]]:
    """
    Normalize a code cell. Returns (code, magics_commented, future_imports).

    - Comments out IPython magics/shell lines, but only at statement start.
    - Extracts top-level `from __future__` imports so they can be hoisted.
    - Strips trailing whitespace, except where it is part of a multi-line
      string's value.
    """
    lines = _normalize_newlines(source).split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return "", 0, []

    out: list[str] = []
    futures: list[str] = []
    magics = 0
    body = lines

    if comment_magics:
        cell_magic = CELL_MAGIC_RE.match(lines[0])
        if cell_magic:
            magics += 1
            if cell_magic.group(1) in PY_BODY_CELL_MAGICS:
                out.append(f"# [cell magic] {lines[0].strip()}")
                body = lines[1:]
            else:
                # The whole cell is non-Python (%%bash, %%html, %%writefile, ...)
                out.extend(f"# [cell magic] {l.rstrip()}" if l.strip() else "#" for l in lines)
                return "\n".join(out), magics, []

    state = _ScanState()
    for line in body:
        if state.at_statement_start and line.strip():
            if comment_magics:
                match = LINE_MAGIC_RE.match(line) or ASSIGN_MAGIC_RE.match(line)
                if match:
                    indent, stmt = match.groups()
                    out.append(_comment_magic(indent, stmt.rstrip()))
                    magics += 1
                    continue  # magic content must not affect scanner state
            if FUTURE_IMPORT_RE.match(line):
                futures.append(line.strip())
                continue

        _scan_line(line, state)
        # Keep trailing whitespace only if this line ends inside a string.
        out.append(line if state.string_delim else line.rstrip())

    return "\n".join(out).strip("\n"), magics, futures


# ---------------------------------------------------------------------------
# Core conversion
# ---------------------------------------------------------------------------

def _load_notebook(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    nb = json.loads(raw)

    if not isinstance(nb, dict):
        raise NotebookFormatError("Top-level JSON value is not an object.")
    if "cells" not in nb:
        if "worksheets" in nb:
            raise NotebookFormatError(
                "nbformat v3 is not supported. Upgrade it with: "
                "jupyter nbconvert --to notebook --nbformat 4 <file>"
            )
        raise NotebookFormatError(
            "Missing 'cells' key; this does not look like a Jupyter notebook."
        )
    if not isinstance(nb["cells"], list):
        raise NotebookFormatError("'cells' must be a list.")

    return nb


def convert_notebook(
    path: str | Path,
    md_style: MarkdownStyle = DEFAULT_MD_STYLE,
    cell_markers: bool = False,
    comment_magics: bool = True,
) -> tuple[str, ConversionStats]:
    """Parse a notebook and return (python_script_source, stats)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    nb = _load_notebook(path)
    stats = ConversionStats(total_cells=len(nb["cells"]))

    # (kind, text) where kind is "text" or "code"
    blocks: list[tuple[str, str]] = []
    futures: list[str] = []

    for cell in nb["cells"]:
        if not isinstance(cell, dict):
            stats.skipped_other += 1
            continue

        cell_type = cell.get("cell_type", "code")
        raw_src = _join(cell.get("source"))

        if cell_type in ("markdown", "raw"):
            if md_style == "ignore":
                stats.skipped_text += 1
                continue

            cleaned = _clean_markdown(raw_src)
            if not cleaned:
                stats.skipped_empty += 1
                continue

            if cell_type == "markdown":
                stats.markdown_cells += 1
            else:
                stats.raw_cells += 1
            marker = f"# %% [{cell_type}]\n" if cell_markers else ""
            blocks.append(("text", marker + _format_markdown(cleaned, md_style)))

        elif cell_type == "code":
            code, magics, cell_futures = _sanitize_code(raw_src, comment_magics)
            if not code and not cell_futures:
                stats.skipped_empty += 1
                continue

            stats.code_cells += 1
            stats.commented_magics += magics
            futures.extend(cell_futures)
            if code:
                marker = "# %%\n" if cell_markers else ""
                blocks.append(("code", marker + code))

        else:
            stats.skipped_other += 1

    # Assemble: header -> module docstring (first Markdown cell) -> __future__ -> rest.
    # Comments don't count as statements, so a leading """ literal (even after
    # the shebang or `# %% [markdown]`) is still the module docstring.
    parts: list[str] = [f"#!/usr/bin/env python3\n# Converted from: {path.name}"]
    rest = blocks
    if md_style == "docstring" and blocks and blocks[0][0] == "text":
        parts.append(blocks[0][1])
        rest = blocks[1:]

    unique_futures = list(dict.fromkeys(futures))
    stats.hoisted_futures = len(unique_futures)
    if unique_futures:
        marker = "# %%\n" if cell_markers else ""
        parts.append(marker + "\n".join(unique_futures))

    parts.extend(text for _, text in rest)
    return "\n\n".join(parts) + "\n", stats


def validate_python(script: str, filename: str = "<generated>") -> Optional[str]:
    """Return a human-readable error if the script isn't valid Python, else None."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # e.g. invalid escapes in user code
            ast.parse(script, filename=filename)
    except SyntaxError as exc:
        return f"line {exc.lineno}: {exc.msg}"
    return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="notebook_to_py",
        description="Convert a Jupyter Notebook (.ipynb) into a clean Python script (.py).",
    )
    parser.add_argument("notebook", type=Path, help="Path to input .ipynb file")
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output .py path (defaults to <notebook_stem>.py; use '-' for stdout)",
    )
    parser.add_argument(
        "--md-style",
        choices=("docstring", "comment", "ignore"),
        default=DEFAULT_MD_STYLE,
        help='How to render Markdown/raw cells: """docstrings""" (default), '
             "# comments, or ignore",
    )
    parser.add_argument(
        "--cell-markers",
        action="store_true",
        help="Include '# %%%%' cell delimiters for VS Code / PyCharm / Spyder",
    )
    parser.add_argument(
        "--no-magics-comment",
        action="store_true",
        help="Leave IPython %%magic and !shell lines uncommented",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 2 (and write nothing) if the result is not valid Python",
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress the stderr summary",
    )
    return parser


def _summary(src: Path, dest: str, stats: ConversionStats) -> str:
    details = [
        f"{stats.code_cells} code",
        f"{stats.markdown_cells} markdown",
        f"{stats.raw_cells} raw",
        f"{stats.skipped_empty} empty skipped",
    ]
    if stats.skipped_text:
        details.append(f"{stats.skipped_text} text ignored")
    if stats.skipped_other:
        details.append(f"{stats.skipped_other} unknown skipped")
    details.append(f"{stats.commented_magics} magics commented")
    if stats.hoisted_futures:
        details.append(f"{stats.hoisted_futures} __future__ hoisted")
    return f"[notebook_to_py] {src} -> {dest} ({', '.join(details)})"


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    to_stdout = args.output == "-"
    out_path: Optional[Path] = None
    if not to_stdout:
        out_path = Path(args.output) if args.output else args.notebook.with_suffix(".py")

    try:
        script, stats = convert_notebook(
            path=args.notebook,
            md_style=args.md_style,
            cell_markers=args.cell_markers,
            comment_magics=not args.no_magics_comment,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(
            f"Error: invalid JSON in notebook (line {exc.lineno}, column {exc.colno}): {exc.msg}",
            file=sys.stderr,
        )
        return 1
    except UnicodeDecodeError:
        print("Error: the notebook is not valid UTF-8.", file=sys.stderr)
        return 1
    except NotebookFormatError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    problem = validate_python(script, str(out_path or "<stdout>"))
    if problem:
        level = "Error" if args.strict else "Warning"
        print(f"{level}: generated script is not valid Python ({problem})", file=sys.stderr)
        if args.strict:
            return 2

    try:
        if to_stdout:
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8")
            sys.stdout.write(script)
        else:
            assert out_path is not None
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(script, encoding="utf-8")
    except OSError as exc:
        print(f"Error: could not write output: {exc}", file=sys.stderr)
        return 1

    if not args.quiet:
        print(_summary(args.notebook, "<stdout>" if to_stdout else str(out_path), stats),
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())