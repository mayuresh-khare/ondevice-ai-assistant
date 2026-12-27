"""
Document ingestion and lightweight TF-IDF retrieval module for OnDevice AI Assistant.

This module handles:
1. Extracting text from PDF files using PyMuPDF while preserving 1-based page numbers.
2. Splitting extracted text into overlapping word-based chunks with exact page metadata.
3. Building, saving, and loading a local scikit-learn TF-IDF retrieval index.
4. Retrieving the most relevant passages for a user query using cosine similarity.

Designed to stay lightweight and responsive on an 8 GB RAM Windows laptop.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pymupdf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Default settings (kept local here until config.py is implemented)
# ---------------------------------------------------------------------------
DEFAULT_PDF_PATH = Path("data/curriculum.pdf")
DEFAULT_INDEX_DIR = Path("data/index")
DEFAULT_CHUNK_SIZE = 500      # approximate number of words per chunk
DEFAULT_OVERLAP = 80          # overlapping words carried into the next chunk
DEFAULT_TOP_K = 4             # default number of passages to retrieve
MAX_TFIDF_FEATURES = 20_000   # bounds vocabulary memory on 8 GB RAM laptops

VECTORIZER_FILENAME = "tfidf_vectorizer.joblib"
MATRIX_FILENAME = "tfidf_matrix.joblib"
CHUNKS_FILENAME = "chunks.json"
METADATA_FILENAME = "index_meta.json"

logger = logging.getLogger(__name__)

# Patterns used for academic PDF cleanup and section-aware chunking:
# 1. Running header prefix ending with "| Regulations YYYY <page>"
_RUNNING_HEADER_RX = re.compile(
    r"^(.*?\|\s*Regulations\s*\d{4}\s+\d{1,3})\s*",
    re.IGNORECASE,
)
# 2. Syllabus course heading followed by LTPC numbers or "Course Objectives"
_COURSE_HEADING_RX = re.compile(
    r"(22[A-Z]{2,4}\d{2,3}(?:\s*/\s*22[A-Z]{2,4}\d{2,3})*\s+"
    r"[A-Z][A-Z0-9\s,&:/()\-]{2,70}?)\s+"
    r"(?=\d+\s+\d+\s+\d+\s+\d+|Course\s+Objectives)"
)


def _normalize_header_signature(header_text: str) -> str:
    """Normalize digits, dots, and whitespace so repeating page headers match."""
    sig = re.sub(r"\d+", "#", header_text.strip().lower())
    sig = re.sub(r"\.", "", sig)
    return re.sub(r"\s+", " ", sig)


def strip_repeating_headers(
    pages: list[dict[str, Any]],
    min_doc_fraction: float = 0.20,
) -> tuple[list[dict[str, Any]], int]:
    """
    Dynamically detect and remove boilerplate running headers that repeat across
    many pages of the same PDF (for example, a header repeating 'Minimum Credits'
    on 343/350 pages).

    Why this matters for TF-IDF:
        When a key phrase appears on ~98% of pages as a running header, IDF
        collapses its weight to nearly zero, causing queries about that phrase
        to retrieve unrelated pages. Removing only the repeated header preserves
        the real body statements (such as Page 8's curriculum heading and Page 19's
        credit summary table) and restores accurate retrieval scores.
    """
    if not pages:
        return [], 0

    grouped_counts: dict[str, Counter[str]] = {}
    doc_sizes: Counter[str] = Counter()

    for page in pages:
        source = page.get("source_file", "unknown.pdf")
        doc_sizes[source] += 1
        match = _RUNNING_HEADER_RX.match(page.get("text", ""))
        if match:
            sig = _normalize_header_signature(match.group(1))
            grouped_counts.setdefault(source, Counter())[sig] += 1

    repeating_by_doc: dict[str, set[str]] = {}
    for source, counter in grouped_counts.items():
        threshold = max(3, int(doc_sizes[source] * min_doc_fraction))
        repeating_by_doc[source] = {
            sig for sig, count in counter.items() if count >= threshold
        }

    cleaned_pages: list[dict[str, Any]] = []
    stripped_count = 0

    for page in pages:
        source = page.get("source_file", "unknown.pdf")
        text = page.get("text", "")
        repeating = repeating_by_doc.get(source, set())
        if repeating:
            match = _RUNNING_HEADER_RX.match(text)
            if match and _normalize_header_signature(match.group(1)) in repeating:
                text = text[match.end():].strip()
                stripped_count += 1

        if not text:
            continue
        cleaned_pages.append({**page, "text": text})

    return cleaned_pages, stripped_count


def detect_page_sections(ordered_pages: list[dict[str, Any]]) -> list[str]:
    """
    Assign each ordered page its active section/course heading (e.g.
    '22AI503 MACHINE LEARNING' or 'Curriculum Overview').

    Only triggers a new course section when a course heading appears on a page
    containing 'Course Objectives', avoiding false hits inside overview tables.
    """
    sections: list[str] = []
    active_section = "Front Matter"

    for page in ordered_pages:
        page_num = int(page["page_number"])
        text = page.get("text", "")

        if "Course Objectives" in text:
            match = _COURSE_HEADING_RX.search(text)
            if match:
                active_section = re.sub(r"\s+", " ", match.group(1)).strip()
        elif page_num <= 19 and active_section == "Front Matter":
            active_section = "Curriculum Overview"

        sections.append(active_section)

    return sections


def _clean_text(text: str) -> str:
    """Normalize PDF whitespace while keeping readable single spaces."""
    # Replace non-breaking spaces and collapse repeated whitespace/newlines.
    cleaned = text.replace("\xa0", " ")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def extract_pages(pdf_path: str | Path) -> list[dict[str, Any]]:
    """
    Extract non-empty pages from a PDF file using PyMuPDF.

    Args:
        pdf_path: Path to the input PDF document.

    Returns:
        A list of dictionaries, one per non-empty page, each containing:
        - "page_number": original 1-based PDF page number (int)
        - "source_file": PDF filename (str)
        - "text": cleaned extracted text (str)

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        ValueError: If the PDF cannot be opened, is encrypted, or has no text.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    pages: list[dict[str, Any]] = []
    skipped_empty = 0
    failed_pages = 0

    try:
        # Context manager ensures the PDF handle and memory are released promptly.
        with pymupdf.open(path) as doc:
            if doc.is_encrypted:
                raise ValueError(
                    f"PDF '{path.name}' is encrypted and cannot be read without a password."
                )

            total_pages = len(doc)
            for page_index in range(total_pages):
                page_number = page_index + 1  # preserve 1-based PDF page numbering
                try:
                    page = doc.load_page(page_index)
                    raw_text = page.get_text("text") or ""
                    cleaned_text = _clean_text(raw_text)
                except Exception as exc:
                    failed_pages += 1
                    logger.warning(
                        "Skipping page %d of '%s' due to extraction error: %s",
                        page_number,
                        path.name,
                        exc,
                    )
                    continue

                if not cleaned_text:
                    skipped_empty += 1
                    continue

                pages.append(
                    {
                        "page_number": page_number,
                        "source_file": path.name,
                        "text": cleaned_text,
                    }
                )

    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to open or read PDF '{path}': {exc}") from exc

    logger.info(
        "Extracted %d non-empty page(s) from '%s' (skipped %d empty, %d failed).",
        len(pages),
        path.name,
        skipped_empty,
        failed_pages,
    )

    if not pages:
        raise ValueError(
            f"No extractable text was found in '{path.name}'. "
            "It may be empty or contain only scanned images."
        )

    return pages


def _pages_for_word_span(
    start_idx: int,
    end_idx: int,
    page_spans: list[tuple[int, int, int]],
) -> list[int]:
    """
    Return the sorted list of original 1-based page numbers whose words fall
    inside the half-open word index interval [start_idx, end_idx).
    """
    page_numbers: list[int] = []
    for span_start, span_end, page_number in page_spans:
        if span_end <= start_idx:
            continue
        if span_start >= end_idx:
            break
        page_numbers.append(page_number)
    return page_numbers


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    strip_headers: bool = True,
    section_aware: bool = True,
) -> list[dict[str, Any]]:
    """
    Split extracted PDF pages into overlapping word chunks while keeping
    exact source page attribution and active course/section metadata.

    When `strip_headers=True`, repeating page headers are dynamically removed
    so boilerplate phrases (e.g., repeated on >90% of pages) do not distort
    TF-IDF weights. Real body statements remain intact.

    When `section_aware=True`, consecutive pages sharing the same course/section
    heading are chunked together so one course's references never bleed into the
    next course's syllabus.

    Args:
        pages: Output list from `extract_pages()`.
        chunk_size: Target number of words per chunk (default: 500).
        overlap: Number of words shared between consecutive chunks (default: 80).
        strip_headers: Dynamically remove repeating running headers.
        section_aware: Start a new chunk whenever a new course heading begins.

    Returns:
        A list of chunk dictionaries with fields:
        - "chunk_id": sequential integer ID
        - "source_file": PDF filename
        - "section": detected section or course heading
        - "page_numbers": sorted list of 1-based PDF page numbers in this chunk
        - "start_page": first page number in this chunk
        - "end_page": last page number in this chunk
        - "word_count": exact word count of this chunk
        - "text": chunk text string
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_size.")
    if not pages:
        return []

    working_pages = pages
    if strip_headers:
        working_pages, stripped_count = strip_repeating_headers(pages)
        if stripped_count:
            logger.info("Stripped repeating running headers from %d page(s).", stripped_count)

    # Group pages by source_file so multi-document lists never mix metadata.
    grouped_pages: dict[str, list[dict[str, Any]]] = {}
    for page in working_pages:
        source = page.get("source_file", "unknown.pdf")
        grouped_pages.setdefault(source, []).append(page)

    chunks: list[dict[str, Any]] = []
    chunk_id = 0
    step = chunk_size - overlap

    for source_file, doc_pages in grouped_pages.items():
        # Ensure pages are processed in their original ascending PDF order.
        ordered_pages = sorted(doc_pages, key=lambda p: int(p["page_number"]))

        if section_aware:
            page_sections = detect_page_sections(ordered_pages)
        else:
            page_sections = ["Document"] * len(ordered_pages)

        # Group consecutive pages that belong to the same section/course.
        section_groups: list[tuple[str, list[dict[str, Any]]]] = []
        for page, section in zip(ordered_pages, page_sections):
            if not section_groups or section_groups[-1][0] != section:
                section_groups.append((section, [page]))
            else:
                section_groups[-1][1].append(page)

        for section_name, sec_pages in section_groups:
            all_words: list[str] = []
            page_spans: list[tuple[int, int, int]] = []

            for page in sec_pages:
                page_text = _clean_text(page.get("text", ""))
                if not page_text:
                    continue

                words = page_text.split()
                if not words:
                    continue

                span_start = len(all_words)
                all_words.extend(words)
                span_end = len(all_words)
                page_spans.append((span_start, span_end, int(page["page_number"])))

            total_words = len(all_words)
            if total_words == 0:
                continue

            start = 0
            while start < total_words:
                end = min(start + chunk_size, total_words)
                chunk_words = all_words[start:end]
                chunk_pages_list = _pages_for_word_span(start, end, page_spans)

                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "source_file": source_file,
                        "section": section_name,
                        "page_numbers": chunk_pages_list,
                        "start_page": chunk_pages_list[0],
                        "end_page": chunk_pages_list[-1],
                        "word_count": len(chunk_words),
                        "text": " ".join(chunk_words),
                    }
                )
                chunk_id += 1

                # Stop once the window has reached the end of this section.
                if end == total_words:
                    break
                start += step

    logger.info(
        "Created %d chunk(s) (chunk_size=%d words, overlap=%d words, section_aware=%s).",
        len(chunks),
        chunk_size,
        overlap,
        section_aware,
    )
    return chunks


def save_index(
    vectorizer: TfidfVectorizer,
    tfidf_matrix: Any,
    chunks: list[dict[str, Any]],
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """
    Save the fitted TF-IDF vectorizer, sparse matrix, chunks, and metadata locally.

    Storing chunks as UTF-8 JSON keeps them easy to inspect and debug, while
    joblib efficiently serializes the sparse scikit-learn matrix.
    """
    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(vectorizer, out_dir / VECTORIZER_FILENAME)
    joblib.dump(tfidf_matrix, out_dir / MATRIX_FILENAME)

    with (out_dir / CHUNKS_FILENAME).open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    meta = metadata.copy() if metadata else {}
    meta.update(
        {
            "total_chunks": len(chunks),
            "vocab_size": len(vectorizer.vocabulary_),
            "matrix_shape": list(tfidf_matrix.shape),
        }
    )
    with (out_dir / METADATA_FILENAME).open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info("Saved retrieval index to '%s'.", out_dir)
    return out_dir


def load_index(index_dir: str | Path = DEFAULT_INDEX_DIR) -> dict[str, Any]:
    """
    Load a previously saved TF-IDF retrieval index from disk.

    Returns:
        Dictionary containing:
        - "vectorizer": fitted TfidfVectorizer
        - "tfidf_matrix": sparse float32 TF-IDF matrix
        - "chunks": list of chunk dicts with text and page metadata
        - "metadata": dict of index build metadata
    """
    in_dir = Path(index_dir)
    required_files = [
        in_dir / VECTORIZER_FILENAME,
        in_dir / MATRIX_FILENAME,
        in_dir / CHUNKS_FILENAME,
    ]
    missing = [str(p) for p in required_files if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete or missing index in '{in_dir}'. Missing files: {', '.join(missing)}"
        )

    vectorizer = joblib.load(in_dir / VECTORIZER_FILENAME)
    tfidf_matrix = joblib.load(in_dir / MATRIX_FILENAME)

    with (in_dir / CHUNKS_FILENAME).open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    meta_path = in_dir / METADATA_FILENAME
    metadata: dict[str, Any] = {}
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)

    return {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "chunks": chunks,
        "metadata": metadata,
    }


def build_index(
    pdf_path: str | Path = DEFAULT_PDF_PATH,
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    max_features: int = MAX_TFIDF_FEATURES,
) -> dict[str, Any]:
    """
    Run the full ingestion pipeline: extract pages, chunk text, fit TF-IDF,
    and persist the index to disk.

    Returns:
        The in-memory index dictionary (same structure as `load_index()`).
    """
    path = Path(pdf_path)
    pages = extract_pages(path)
    non_empty_page_count = len(pages)
    total_document_words = sum(len(page["text"].split()) for page in pages)

    chunks = chunk_pages(
        pages,
        chunk_size=chunk_size,
        overlap=overlap,
        strip_headers=True,
        section_aware=True,
    )
    if not chunks:
        raise ValueError(f"No text chunks could be created from '{path.name}'.")

    # Release raw page strings before vectorizing to keep peak RAM low.
    pages.clear()

    # Include the real active section/course heading when vectorizing so
    # syllabus units (e.g., "UNIT I") stay linked to their course title.
    texts = [
        f"{chunk['section']}. {chunk['text']}"
        if chunk.get("section") and chunk["section"] not in ("Document", "Front Matter")
        else chunk["text"]
        for chunk in chunks
    ]

    # float32 cuts sparse matrix memory roughly in half vs float64.
    # Unigrams + bigrams help match multi-word curriculum terms and course titles.
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        max_features=max_features,
        dtype=np.float32,
    )
    tfidf_matrix = vectorizer.fit_transform(texts)

    metadata = {
        "source_file": path.name,
        "source_path": str(path),
        "non_empty_pages": non_empty_page_count,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "max_features": max_features,
        "total_document_words": total_document_words,
        "total_chunk_words": sum(chunk["word_count"] for chunk in chunks),
    }

    save_index(
        vectorizer=vectorizer,
        tfidf_matrix=tfidf_matrix,
        chunks=chunks,
        index_dir=index_dir,
        metadata=metadata,
    )

    metadata_with_stats = {
        **metadata,
        "total_chunks": len(chunks),
        "vocab_size": len(vectorizer.vocabulary_),
        "matrix_shape": list(tfidf_matrix.shape),
    }

    return {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "chunks": chunks,
        "metadata": metadata_with_stats,
    }


def retrieve_passages(
    query: str,
    index: dict[str, Any],
    top_k: int = DEFAULT_TOP_K,
    min_score: float = 0.0,
) -> list[dict[str, Any]]:
    """
    Retrieve the most relevant chunks for a query using TF-IDF cosine similarity.

    Args:
        query: User question or search phrase.
        index: Index dictionary returned by `build_index()` or `load_index()`.
        top_k: Maximum number of passages to return.
        min_score: Minimum cosine similarity score required to include a passage.

    Returns:
        List of matching passage dicts sorted from highest to lowest similarity.
        Each item contains the chunk fields plus "score" (float in [0.0, 1.0]).
    """
    cleaned_query = _clean_text(query)
    if not cleaned_query or top_k <= 0:
        return []

    vectorizer: TfidfVectorizer = index["vectorizer"]
    tfidf_matrix = index["tfidf_matrix"]
    chunks: list[dict[str, Any]] = index["chunks"]

    if not chunks:
        return []

    query_vector = vectorizer.transform([cleaned_query])
    scores = cosine_similarity(query_vector, tfidf_matrix).ravel()

    # Sort indices by descending similarity score.
    ranked_indices = np.argsort(scores)[::-1]

    results: list[dict[str, Any]] = []
    for idx in ranked_indices:
        score = float(scores[idx])
        if score <= 0.0 or score < min_score:
            break

        chunk = chunks[int(idx)]
        results.append(
            {
                **chunk,
                "score": round(score, 4),
            }
        )
        if len(results) >= top_k:
            break

    return results


def _format_pages(page_numbers: list[int]) -> str:
    """Format a sorted list of page numbers cleanly for terminal output."""
    if not page_numbers:
        return "unknown"
    if len(page_numbers) == 1:
        return str(page_numbers[0])
    return ", ".join(str(p) for p in page_numbers)


def main() -> None:
    """Command-line helper to build the local index and test retrieval."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(
        description="Ingest a PDF document and query the local TF-IDF retrieval index."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=DEFAULT_PDF_PATH,
        help="Path to the PDF file to ingest (default: data/curriculum.pdf).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Directory to save/load the local TF-IDF index (default: data/index).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Target words per chunk (default: 500).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        help="Overlapping words between chunks (default: 80).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Optional test query to run after building or loading the index.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of passages to retrieve for --query (default: 4).",
    )
    parser.add_argument(
        "--query-only",
        action="store_true",
        help="Skip ingestion and load an existing index from --index-dir.",
    )
    args = parser.parse_args()

    if args.query_only:
        index = load_index(args.index_dir)
        print(f"Loaded index from '{args.index_dir}'.")
    else:
        index = build_index(
            pdf_path=args.pdf,
            index_dir=args.index_dir,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
        )
        meta = index["metadata"]
        print(
            f"Index built successfully:\n"
            f"  Source file      : {meta['source_file']}\n"
            f"  Non-empty pages  : {meta['non_empty_pages']}\n"
            f"  Document words   : {meta['total_document_words']}\n"
            f"  Chunk words      : {meta['total_chunk_words']} (includes overlap)\n"
            f"  Total chunks     : {meta['total_chunks']}\n"
            f"  Vocabulary size  : {meta['vocab_size']}\n"
            f"  Index directory  : {args.index_dir}"
        )

    if args.query:
        print(f"\nQuery: {args.query}")
        results = retrieve_passages(args.query, index, top_k=args.top_k)
        if not results:
            print("No matching passages found.")
            return

        for rank, item in enumerate(results, start=1):
            preview = item["text"][:300]
            ellipsis = "..." if len(item["text"]) > 300 else ""
            print(
                f"\n[{rank}] Score: {item['score']:.4f} | "
                f"Page(s): {_format_pages(item['page_numbers'])} | "
                f"Chunk ID: {item['chunk_id']} ({item['word_count']} words)\n"
                f"    {preview}{ellipsis}"
            )


if __name__ == "__main__":
    main()
