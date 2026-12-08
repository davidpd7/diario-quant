#!/usr/bin/env python3
"""
notebook_to_json.py

Convert a Jupyter Notebook (.ipynb) into a compact, minified JSON payload
optimized for LLM context windows.

Schema (one object per non-empty cell):
    id   -> original cell index (stable reference into the notebook)
    type -> "md" | "code" | "raw"
    src  -> source text (single string)
    out  -> cleaned textual output (omitted when empty)

Usage:
    python notebook_to_json.py notebook.ipynb
    python notebook_to_json.py notebook.ipynb -o context.json -m 800
    python notebook_to_json.py notebook.ipynb --no-outputs
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_OUT_CHARS = 500

CELL_TYPE_MAP: dict[str, str] = {"markdown": "md", "code": "code", "raw": "raw"}

# ANSI escape sequences (colored tracebacks, tqdm, rich, etc.)
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
# Inline base64 images in Markdown: ![alt](data:image/png;base64,....)
MD_DATA_URI_RE = re.compile(r"!\[([^\]]*)\]\(\s*data:[^)]*\)")
# Inline base64 images in raw HTML inside Markdown: <img src="data:...">
HTML_DATA_IMG_RE = re.compile(r"<img\b[^>]*\bsrc\s*=\s*([\"'])data:.*?\1[^>]*>", re.IGNORECASE | re.DOTALL)


class NotebookFormatError(ValueError):
    """Raised when the JSON is valid but does not look like a supported notebook."""


@dataclass
class ConversionStats:
    total_cells: int = 0
    kept_cells: int = 0
    skipped_empty: int = 0
    truncated_outputs: int = 0
    input_chars: int = 0


# ---------------------------------------------------------------------------
# Text helpers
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


def _collapse_carriage_returns(text: str) -> str:
    """
    Emulate terminal rendering of '\\r' so progress bars (tqdm, pip, keras)
    collapse to their final state instead of hundreds of intermediate frames.
    """
    lines = []
    for line in text.split("\n"):
        if "\r" in line:
            segments = [s for s in line.split("\r") if s]
            line = segments[-1] if segments else ""
        lines.append(line)
    return "\n".join(lines)


def _clean_text(text: str) -> str:
    """Normalize newlines, drop ANSI codes, collapse progress bars, trim whitespace."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n")
    text = ANSI_RE.sub("", text)
    text = _collapse_carriage_returns(text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text.strip()


def _clean_markdown(text: str) -> str:
    """Replace embedded base64 images with a short placeholder."""
    text = MD_DATA_URI_RE.sub(lambda m: f"[image: {m.group(1)}]" if m.group(1) else "[image]", text)
    text = HTML_DATA_IMG_RE.sub("[image]", text)
    return text.strip()


def _truncate(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate to max_chars (0 disables). Returns (text, was_truncated)."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    omitted = len(text) - max_chars
    return f"{text[:max_chars].rstrip()}\n... [truncated {omitted} chars]", True


# ---------------------------------------------------------------------------
# Output extraction
# ---------------------------------------------------------------------------

def _extract_outputs(outputs: Any) -> str:
    """
    Keep only textual signal:
      - stream             -> stdout / stderr (consecutive chunks merged)
      - execute_result /
        display_data       -> text/plain only (images, HTML, JSON, widgets dropped)
      - error              -> "ename: evalue" (traceback dropped)
    """
    if not isinstance(outputs, list):
        return ""

    # (kind, raw_text) – consecutive chunks of the same stream are merged so that
    # Jupyter's arbitrary chunking doesn't inject spurious newlines.
    chunks: list[tuple[str, str]] = []

    for out in outputs:
        if not isinstance(out, dict):
            continue
        out_type = out.get("output_type")

        if out_type == "stream":
            kind = f"stream:{out.get('name', 'stdout')}"
            text = _join(out.get("text"))
            if chunks and chunks[-1][0] == kind:
                chunks[-1] = (kind, chunks[-1][1] + text)
            else:
                chunks.append((kind, text))

        elif out_type in ("execute_result", "display_data"):
            data = out.get("data")
            if isinstance(data, dict) and "text/plain" in data:
                chunks.append(("result", _join(data["text/plain"])))

        elif out_type == "error":
            ename = out.get("ename") or "Error"
            evalue = out.get("evalue") or ""
            chunks.append(("error", f"{ename}: {evalue}" if evalue else ename))

    parts: list[str] = []
    for kind, raw in chunks:
        text = _clean_text(raw)
        if not text:
            continue
        if kind == "stream:stderr":
            text = f"[stderr] {text}"
        parts.append(text)

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Core conversion
# ---------------------------------------------------------------------------

def _load_notebook(path: Path) -> tuple[dict[str, Any], int]:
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
        raise NotebookFormatError("Missing 'cells' key; this does not look like a Jupyter notebook.")
    if not isinstance(nb["cells"], list):
        raise NotebookFormatError("'cells' must be a list.")

    return nb, len(raw)


def convert_notebook(
    path: str | Path,
    max_out_chars: int = DEFAULT_MAX_OUT_CHARS,
    include_outputs: bool = True,
) -> tuple[list[dict[str, Any]], ConversionStats]:
    """Parse a notebook and return (cleaned_cells, stats)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    nb, input_chars = _load_notebook(path)
    stats = ConversionStats(total_cells=len(nb["cells"]), input_chars=input_chars)
    cleaned: list[dict[str, Any]] = []

    for idx, cell in enumerate(nb["cells"]):
        if not isinstance(cell, dict):
            stats.skipped_empty += 1
            continue

        cell_type = CELL_TYPE_MAP.get(cell.get("cell_type", ""), "code")
        src = _join(cell.get("source"))
        src = _clean_markdown(src) if cell_type == "md" else src.strip()

        if not src:
            stats.skipped_empty += 1
            continue

        entry: dict[str, Any] = {"id": idx, "type": cell_type, "src": src}

        if include_outputs and cell_type == "code":
            out = _extract_outputs(cell.get("outputs"))
            if out:
                out, was_truncated = _truncate(out, max_out_chars)
                stats.truncated_outputs += was_truncated
                entry["out"] = out

        cleaned.append(entry)

    stats.kept_cells = len(cleaned)
    return cleaned, stats


def to_minified_json(cells: list[dict[str, Any]]) -> str:
    return json.dumps(cells, separators=(",", ":"), ensure_ascii=False)


def notebook_to_json(
    ruta_notebook: str | Path,
    ruta_salida: Optional[str | Path] = None,
    max_out_chars: int = DEFAULT_MAX_OUT_CHARS,
    include_outputs: bool = True,
) -> str:
    """Backward-compatible public API: returns the minified JSON string."""
    cells, _ = convert_notebook(ruta_notebook, max_out_chars, include_outputs)
    payload = to_minified_json(cells)
    if ruta_salida:
        Path(ruta_salida).write_text(payload, encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_token_counter() -> tuple[Callable[[str], int], str]:
    """Use tiktoken when installed; otherwise fall back to the ~4 chars/token heuristic."""
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        return (lambda s: len(enc.encode(s, disallowed_special=()))), "tiktoken"
    except Exception:
        return (lambda s: max(1, len(s) // 4)), "~4 chars/token"


def estimate_tokens_from_chars(n_chars: int) -> int:
    return max(1, n_chars // 4)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _non_negative_int(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}")
    if n < 0:
        raise argparse.ArgumentTypeError("must be >= 0 (use 0 to disable truncation)")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="notebook_to_json",
        description="Convert a Jupyter Notebook into a token-efficient JSON payload for LLMs.",
    )
    parser.add_argument("notebook", type=Path, help="Path to the .ipynb file")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Write JSON to this file instead of stdout")
    parser.add_argument("-m", "--max-chars", type=_non_negative_int, default=DEFAULT_MAX_OUT_CHARS,
                        help=f"Max characters per cell output (default: {DEFAULT_MAX_OUT_CHARS}; 0 = no limit)")
    parser.add_argument("--no-outputs", action="store_true",
                        help="Drop all cell outputs (keep only code and markdown)")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Suppress the stderr summary")
    return parser


def _print_summary(path: Path, stats: ConversionStats, payload: str) -> None:
    raw_text = path.read_text(encoding="utf-8")
    count, method = _get_token_counter()
    before, after = count(raw_text), count(payload)
    saved_pct = (1 - after / before) * 100 if before else 0.0

    print(
        f"[notebook_to_json] {path.name}: "
        f"{stats.kept_cells}/{stats.total_cells} cells kept "
        f"({stats.skipped_empty} empty skipped, {stats.truncated_outputs} outputs truncated) | "
        f"tokens ~{before:,} -> ~{after:,} ({saved_pct:.1f}% saved, {method})",
        file=sys.stderr,
    )


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        cells, stats = convert_notebook(
            args.notebook,
            max_out_chars=args.max_chars,
            include_outputs=not args.no_outputs,
        )
        payload = to_minified_json(cells)

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload, encoding="utf-8")
            if not args.quiet:
                print(f"[notebook_to_json] Saved to: {args.output}", file=sys.stderr)
        else:
            # Avoid UnicodeEncodeError on consoles with non-UTF-8 default encodings.
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8")
            sys.stdout.write(payload + "\n")

        if not args.quiet:
            _print_summary(args.notebook, stats, payload)
        return 0

    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in notebook (line {e.lineno}, column {e.colno}): {e.msg}", file=sys.stderr)
    except UnicodeDecodeError:
        print("Error: the notebook is not valid UTF-8.", file=sys.stderr)
    except NotebookFormatError as e:
        print(f"Error: {e}", file=sys.stderr)
    except OSError as e:
        print(f"Error: I/O failure: {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())