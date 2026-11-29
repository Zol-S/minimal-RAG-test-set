#!/usr/bin/env python3
"""
CLI app to export FAISS-backed knowledge base chunks to a CSV file.

Expects a KB directory produced by build_kb.py containing:
  - chunks.jsonl
  - index.faiss  (optional; used only to verify count when present)

CSV columns (default mapping):
  - source   : value passed via --source
  - chunks   : the text of each chunk          (from record["text"])
  - chapter  : the dataset field of each chunk (from record["dataset"])

The field mapping is configurable via --map (see --help).

Example invocation:
python -m export_faiss_to_csv
    --source faiss
    --kb-dir ../kb/44d5fde8e5
    --output ../data/knowledge_base_export/faiss_export.csv
"""

from __future__ import annotations

import os
import csv
import sys
import json

import argparse
import tempfile

from typing import Any
from pathlib import Path

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_chunks(path: str | Path, *, skip_bad_lines: bool = False) -> list[dict[str, Any]]:
    """Load JSONL records. Reports line numbers on decode errors.

    If *skip_bad_lines* is True, malformed lines are skipped with a warning;
    otherwise the first error aborts the load.
    """
    records: list[dict[str, Any]] = []
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                msg = f"Error: {path}:{lineno}: invalid JSON ({exc.msg})"
                if skip_bad_lines:
                    print(msg + " — skipping line", file=sys.stderr)
                else:
                    print(msg, file=sys.stderr)
                    sys.exit(1)

    return records


def validate_records(
    records: list[dict[str, Any]],
    required_keys: set[str],
) -> None:
    """Ensure every record contains the keys needed by the field mapping."""
    for i, rec in enumerate(records):
        missing = required_keys - rec.keys()
        if missing:
            print(
                f"Error: record {i} is missing required key(s): "
                f"{', '.join(sorted(missing))}",
                file=sys.stderr,
            )
            sys.exit(1)


# ---------------------------------------------------------------------------
# Export core (reusable)
# ---------------------------------------------------------------------------

def export_to_csv(
    records: list[dict[str, Any]],
    output_path: str | Path,
    *,
    source: str,
    field_map: dict[str, str],
) -> int:
    """Write *records* to CSV using *field_map*.

    *field_map* maps CSV column name → record key.
    A special column named ``source`` is filled with the *source* argument
    and does not come from the records.

    Returns the number of rows written.
    Uses an atomic write (temp file + replace) so a crash never leaves a
    half-written CSV.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Columns: "source" first, then the mapped ones in the order given
    fieldnames = ["source"] + list(field_map.keys())

    # Write to a temporary file in the same directory, then atomically replace
    fd, tmp_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
                quoting=csv.QUOTE_MINIMAL,
            )
            writer.writeheader()
            for rec in records:
                row = {"source": source}
                for csv_col, rec_key in field_map.items():
                    row[csv_col] = rec[rec_key]
                writer.writerow(row)

        os.replace(tmp_name, output_path)
    except Exception:
        # Clean up the temp file on any failure
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

    return len(records)


# ---------------------------------------------------------------------------
# FAISS (optional)
# ---------------------------------------------------------------------------

def maybe_check_faiss(index_path: Path, n_chunks: int) -> None:
    """If index.faiss exists and faiss is importable, verify vector count."""
    if not index_path.is_file():
        print(
            f"Note: {index_path} not found — skipping FAISS count check.",
            file=sys.stderr,
        )
        return

    try:
        import faiss  # type: ignore
    except ImportError:
        print(
            "Note: faiss package not installed — skipping index count check.",
            file=sys.stderr,
        )
        return

    try:
        index = faiss.read_index(str(index_path))
    except Exception as exc:
        print(
            f"Warning: could not read FAISS index ({exc}). "
            "Proceeding with chunks.jsonl only.",
            file=sys.stderr,
        )
        return

    if index.ntotal != n_chunks:
        print(
            f"Warning: FAISS index has {index.ntotal} vectors but "
            f"chunks.jsonl has {n_chunks} records. "
            "Proceeding with chunks.jsonl order.",
            file=sys.stderr,
        )


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

def parse_field_map(raw: str | None) -> dict[str, str]:
    """Parse --map argument of the form 'csv_col=rec_key,csv_col=rec_key,...'.

    Default mapping (when *raw* is None):
        chunks=text, chapter=dataset
    """
    if not raw:
        return {"chunks": "text", "chapter": "dataset"}

    mapping: dict[str, str] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            print(
                f"Error: invalid --map entry '{part}'. "
                "Expected form: csv_column=record_key",
                file=sys.stderr,
            )
            sys.exit(1)
        csv_col, rec_key = part.split("=", 1)
        csv_col, rec_key = csv_col.strip(), rec_key.strip()
        if not csv_col or not rec_key:
            print(f"Error: empty name in --map entry '{part}'", file=sys.stderr)
            sys.exit(1)
        if csv_col == "source":
            print(
                "Error: 'source' is reserved and cannot be used in --map",
                file=sys.stderr,
            )
            sys.exit(1)
        mapping[csv_col] = rec_key

    if not mapping:
        print("Error: --map produced an empty mapping", file=sys.stderr)
        sys.exit(1)

    return mapping


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export FAISS knowledge-base chunks to CSV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
field mapping examples:
  (default)                 chunks=text,chapter=dataset
  --map text=text,id=id     keep original key names as column headers
  --map body=text           single column named 'body' from record['text']
""",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Value written into the 'source' column of every row",
    )
    parser.add_argument(
        "--kb-dir",
        required=True,
        help="Directory that contains chunks.jsonl "
             "(and optionally index.faiss)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="export.csv",
        help="Path of the CSV file to write (default: export.csv)",
    )
    parser.add_argument(
        "--map",
        metavar="COL=KEY,...",
        default=None,
        help="Comma-separated CSV-column=record-key pairs. "
             "Default: chunks=text,chapter=dataset",
    )
    parser.add_argument(
        "--skip-bad-lines",
        action="store_true",
        help="Skip malformed JSONL lines instead of aborting",
    )
    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.source.strip():
        print("Error: --source must be a non-empty string", file=sys.stderr)
        sys.exit(1)

    kb_dir = Path(args.kb_dir)
    chunks_path = kb_dir / "chunks.jsonl"
    index_path = kb_dir / "index.faiss"

    if not chunks_path.is_file():
        print(f"Error: {chunks_path} not found", file=sys.stderr)
        sys.exit(1)

    field_map = parse_field_map(args.map)
    required_keys = set(field_map.values())

    chunks = load_chunks(chunks_path, skip_bad_lines=args.skip_bad_lines)
    if not chunks:
        print("Error: no records found in chunks.jsonl", file=sys.stderr)
        sys.exit(1)

    validate_records(chunks, required_keys)
    maybe_check_faiss(index_path, len(chunks))

    n = export_to_csv(
        chunks,
        args.output,
        source=args.source,
        field_map=field_map,
    )
    print(f"Exported {n} rows to {args.output}")


if __name__ == "__main__":
    main()
