#!/usr/bin/env python3
"""
PDF to Chunked CSV Exporter

Accepts a PDF, detects chapters, extracts text per chapter, splits the text
into chunks using langchain's RecursiveCharacterTextSplitter, and writes a
comma-separated file (with a timestamp added to the filename via Log.save_file)
with columns:

    source, chunks, chapter

Usage examples:
    python src/export_pdf_to_csv.py book.pdf -o output/
    python src/export_pdf_to_csv.py book.pdf -o results/chunks.csv --chunk-size 500 --chunk-overlap 0
"""

import argparse
import re
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pandas as pd
import pymupdf  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Make `core` importable when run as `python src/export_pdf_to_csv.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.Helper import Log  # noqa: E402


# ----------------------------------------------------------------------
# Chapter detection
# ----------------------------------------------------------------------
_ROMAN = r"(?=[IVX])X{0,3}(?:IX|IV|V?I{0,3})"  # I..XXXIX, upper case only

CHAPTER_PATTERNS = [
    # CHAPTER 1  /  Chapter 1: Title  /  chapter IV
    re.compile(r"^(?i:chapter|chapt\.?)\s+([IVXLCDM]+|\d+)(?![A-Za-z])[\.\:\-\s]*(.*)$"),
    # 1. Title  or  1 Title
    re.compile(r"^(\d+)[\.\:\-\s]+(.+)$"),
    # I. Title  (punctuation required so ordinary sentences are not headings)
    re.compile(rf"^({_ROMAN})[\.\:\-]\s*(.+)$"),
]


def detect_chapter(line: str) -> Optional[Tuple[str, str]]:
    """Return (number, title) if the line looks like a chapter heading."""
    line = line.strip()
    if not line or len(line) > 120:
        return None
    for pat in CHAPTER_PATTERNS:
        m = pat.match(line)
        if m:
            return m.group(1).strip(), m.group(2).strip()
    return None


def read_pages(pdf_path: Path) -> List[str]:
    """Plain text of every page, in order."""
    with pymupdf.open(pdf_path) as doc:
        return [page.get_text("text") for page in doc]


def discover_structure(pages: Sequence[str]) -> List[dict]:
    """
    Detect chapter headings in the page texts and return sections:
    [{"title": "...", "page_start": int, "page_end": int}, ...]  (1-based pages)
    """
    sections: List[dict] = []
    seen_titles = set()

    for page_num, text in enumerate(pages, start=1):
        for line in text.splitlines():
            detected = detect_chapter(line)
            if not detected:
                continue
            num, raw_title = detected
            title = f"Chapter {num}: {raw_title}" if raw_title else f"Chapter {num}"
            if title in seen_titles:
                continue
            sections.append({"title": title, "page_start": page_num})
            seen_titles.add(title)

    for i, sec in enumerate(sections):
        end = sections[i + 1]["page_start"] - 1 if i + 1 < len(sections) else len(pages)
        sec["page_end"] = max(end, sec["page_start"])
    return sections


# ----------------------------------------------------------------------
# Text extraction & chunking
# ----------------------------------------------------------------------
def extract_text_for_range(pages: Sequence[str], page_start: int, page_end: int) -> str:
    """Join the text of a 1-based inclusive page range."""
    start_idx = max(0, page_start - 1)
    end_idx = min(len(pages), page_end)
    return "\n".join(pages[start_idx:end_idx]).strip()


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 0) -> list[str]:
    """
    Split text using langchain's RecursiveCharacterTextSplitter
    with the requested separators and parameters.
    """
    if not text or not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        separators=[".\n", ". ", "!", "?"],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(text)


def process_pdf(
    pdf_path: Path,
    chunk_size: int = 500,
    chunk_overlap: int = 0,
) -> List[dict]:
    """
    Detect chapters, extract text, chunk it, and return rows for CSV.
    Each row is a dict with keys: source, chunks, chapter
    """
    source_name = pdf_path.name
    pages = read_pages(pdf_path)
    sections = discover_structure(pages)

    if not sections:
        print("No chapter headings detected - treating entire PDF as one section.")
        sections = [
            {"title": "Full Document", "page_start": 1, "page_end": len(pages)}
        ]
    else:
        print(f"Detected {len(sections)} chapter(s). Chunking...")

    rows = []
    for sec in sections:
        text = extract_text_for_range(pages, sec["page_start"], sec["page_end"])
        if not text:
            print(f"  Skipping empty chapter: {sec['title']}")
            continue
        chapter_chunks = chunk_text(text, chunk_size, chunk_overlap)
        print(
            f"  {sec['title']}: {len(chapter_chunks)} chunk(s)  "
            f"(pages {sec['page_start']}-{sec['page_end']})"
        )
        rows.extend(
            {"source": source_name, "chunks": chunk, "chapter": sec["title"]}
            for chunk in chapter_chunks
        )
    return rows


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract chapters from a PDF, chunk the text with "
                    "RecursiveCharacterTextSplitter, and save as CSV "
                    "(columns: source, chunks, chapter) using Log.save_file"
    )
    parser.add_argument("input_filename", help="Input PDF file")
    parser.add_argument(
        "-o", "--output",
        required=True,
        help="Output file path (or directory). A timestamp is added to the "
             "filename via Log.save_file; if a directory is given the base name "
             "will be <pdf_stem>_chunks.csv"
    )
    parser.add_argument(
        "--chunk-size", type=int, default=500,
        help="Maximum characters per chunk (default: 500)"
    )
    parser.add_argument(
        "--chunk-overlap", type=int, default=0,
        help="Character overlap between consecutive chunks (default: 0)"
    )
    args = parser.parse_args(argv)

    input_path = Path(args.input_filename)
    if not input_path.exists():
        raise SystemExit(f"File not found: {input_path}")
    if input_path.suffix.lower() != ".pdf":
        raise SystemExit("Input must be a PDF file.")
    if args.chunk_size < 50:
        raise SystemExit("--chunk-size must be at least 50")
    if args.chunk_overlap < 0 or args.chunk_overlap >= args.chunk_size:
        raise SystemExit("--chunk-overlap must be >= 0 and < chunk-size")

    output_arg = Path(args.output)
    if output_arg.suffix.lower() == ".csv":
        csv_path = output_arg
    else:
        csv_path = output_arg / f"{input_path.stem}_chunks.csv"

    print(f"Processing {input_path.name} ...")
    try:
        rows = process_pdf(input_path, args.chunk_size, args.chunk_overlap)
    except Exception as exc:  # pymupdf raises various errors for corrupt files
        raise SystemExit(f"Could not read {input_path}: {exc}") from exc

    if not rows:
        print("No text could be extracted. Nothing written.")
        return 1

    with Log.save_file(csv_path) as filename:
        pd.DataFrame(rows).to_csv(filename, index=False)

    print(f"\nWrote {len(rows)} chunk(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
