"""
Systematic, resumable evaluation harness for OnDevice AI Assistant (Part B).

Features:
1. Loads 25 PDF-verified test questions from evaluation/test_questions.json
   (10 easy, 10 hard, 5 out-of-document).
2. Runs each question through the exact same local RAG pipeline as app.py
   (data/index/ + local Ollama qwen2.5:1.5b; zero cloud API calls).
3. Measures retrieval time, generation time, total time, Python process RAM,
   and Ollama process RAM (when measurable via psutil).
4. Applies transparent, strict scoring:
   - Answer correctness (0.0 / 0.5 / 1.0 — partial credit never gets 1.0)
   - Retrieval correctness (overlap with ground-truth PDF pages)
   - Citation correctness (requires explicit [Page X] inside the answer)
   - Abstention detection & correctness
   - Heuristic hallucination detection
5. Runs a real Before-vs-After retrieval comparison across all 25 questions
   comparing the original pipeline (no header strip, no section-aware chunking,
   threshold=0.06, no relative filter) against the improved pipeline.
6. Saves resumable JSON, spreadsheet CSV, and GitHub-ready Markdown report.

Compatible with Windows, Python 3.13.5, and 8 GB RAM laptops.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from sklearn.feature_extraction.text import TfidfVectorizer

import app
import config
from ingest import chunk_pages, extract_pages, load_index, retrieve_passages

# ---------------------------------------------------------------------------
# Output Paths (centralized relative to config.EVALUATION_DIR)
# ---------------------------------------------------------------------------
QUESTIONS_PATH = config.EVALUATION_DIR / "test_questions.json"
RESULTS_PATH = config.EVALUATION_DIR / "evaluation_results.json"
REPORT_PATH = config.EVALUATION_DIR / "evaluation_report.md"
COMPARISON_CSV_PATH = config.EVALUATION_DIR / "before_after_comparison.csv"

# Real historical measurements previously observed in this project (never fabricated).
# Questions without a recorded prior LLM run are marked NOT_MEASURED.
HISTORICAL_LLM_NOTES: dict[str, dict[str, str]] = {
    "E01": {
        "historical_llm_status": "MEASURED_PREVIOUS_RUN",
        "historical_llm_note": (
            "Old UI returned only '165' with unrelated pages (e.g. password rules "
            "on Page 150) because running header repeated on 343/350 pages."
        ),
    },
    "H01": {
        "historical_llm_status": "MEASURED_PREVIOUS_RUN",
        "historical_llm_note": (
            "Prior backend run took 73.49 s cold (73.50 s total), returned accurate "
            "22AI045 Unit I topics without inline [Page X] citation; missed 22AI503."
        ),
    },
    "O01": {
        "historical_llm_status": "MEASURED_PREVIOUS_RUN",
        "historical_llm_note": (
            "Old pipeline rejected question (top score 0.0414 < 0.06 threshold), "
            "which is factually appropriate since duration is absent from the PDF."
        ),
    },
}

# Transparent regex patterns detecting natural-language abstention in addition
# to exact config.NOT_FOUND_MESSAGE matches.
_ABSTENTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"cannot find the answer",
        r"not specified in (?:the )?(?:given |provided )?(?:pdf |document )?excerpt",
        r"not mentioned in (?:the )?(?:given |provided )?(?:pdf |document )?excerpt",
        r"not provided in (?:the )?(?:given |provided )?(?:pdf |document )?excerpt",
        r"not stated in (?:the )?(?:given |provided )?(?:pdf |document )?excerpt",
        r"not found in (?:the )?(?:given |provided )?(?:pdf |document )?excerpt",
        r"does not (?:explicitly )?(?:specify|state|mention|contain|provide)",
        r"excerpts? do not (?:explicitly )?(?:specify|state|mention|contain|provide)",
        r"no information (?:is )?(?:provided|available|given) in",
    ]
]


# ---------------------------------------------------------------------------
# Process Memory Helpers
# ---------------------------------------------------------------------------
def get_python_ram_mb() -> float:
    """Return RSS memory (MB) of the current Python evaluation process."""
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


def get_ollama_ram_mb() -> float | None:
    """
    Sum RSS memory (MB) across local Ollama processes and its model runner
    (on Ollama 0.40+ Windows, the loaded model runs inside `llama-server.exe`).
    Returns None if no matching process is visible or access is restricted.
    """
    total_bytes = 0
    found = False
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if "ollama" in name or "llama-server" in name:
                mem = proc.info.get("memory_info")
                if mem is not None:
                    total_bytes += mem.rss
                    found = True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return round(total_bytes / (1024 * 1024), 2) if found else None


# ---------------------------------------------------------------------------
# Transparent Scoring Functions
# ---------------------------------------------------------------------------
def detect_abstention(answer: str, status: str) -> bool:
    """Return True if the system abstained via threshold, exact message, or phrasing."""
    if status in ("abstained_threshold", "abstained_model"):
        return True
    if config.NOT_FOUND_MESSAGE.lower() in (answer or "").lower():
        return True
    return any(rx.search(answer or "") for rx in _ABSTENTION_PATTERNS)


def _extract_raw_cited_pages(answer: str) -> list[int]:
    """Extract ALL page numbers cited inside [Page X] / [Pages X, Y] markers."""
    cited: set[int] = set()
    for block in re.findall(
        r"\[(?:PDF\s+)?Pages?\s*([0-9,\s\-and]+)\]",
        answer or "",
        flags=re.IGNORECASE,
    ):
        for num in re.findall(r"\d+", block):
            cited.add(int(num))
    return sorted(cited)


def score_answer(
    question_item: dict[str, Any],
    answer: str,
    status: str,
    abstention_detected: bool,
) -> tuple[float, list[str], list[str]]:
    """
    Score answer correctness strictly in {0.0, 0.5, 1.0}.

    - Out-of-document: 1.0 iff correctly abstained and no runtime error.
    - Answerable: checks each AND-group in `required_facts` (OR-synonyms inside
      each group).
        * 100% matched -> 1.0
        * >= 50% and < 100% matched -> 0.5 (partial credit, NOT full marks)
        * < 50% matched or abstained or error -> 0.0
    """
    if status == "error":
        return 0.0, [], ["runtime_error"]

    if question_item["expected_abstention"]:
        if abstention_detected:
            return 1.0, ["correct_abstention"], []
        return 0.0, [], ["failed_to_abstain"]

    if abstention_detected:
        return 0.0, [], ["false_abstention"]

    lower_ans = (answer or "").lower()
    # Normalize punctuation variants (e.g. non-breaking hyphens / spaces)
    lower_ans_norm = re.sub(r"[\u2010-\u2015]", "-", lower_ans)
    lower_ans_norm = re.sub(r"\s+", " ", lower_ans_norm)

    required_groups: list[list[str]] = question_item.get("required_facts", [])
    if not required_groups:
        return 0.0, [], ["no_required_facts_defined"]

    matched: list[str] = []
    missing: list[str] = []

    for group in required_groups:
        hit = False
        for variant in group:
            v = variant.lower().strip()
            # Use word boundary for short alphanumeric tokens like "3", "4", "10", "21"
            if re.fullmatch(r"\d+(?:\.\d+)?", v):
                if re.search(rf"(?<!\d){re.escape(v)}(?!\d)", lower_ans_norm):
                    hit = True
                    break
            else:
                if v in lower_ans_norm:
                    hit = True
                    break
        label = " / ".join(group)
        if hit:
            matched.append(label)
        else:
            missing.append(label)

    ratio = len(matched) / len(required_groups)
    if ratio == 1.0:
        return 1.0, matched, missing
    if ratio >= 0.5:
        return 0.5, matched, missing
    return 0.0, matched, missing


def score_retrieval(
    question_item: dict[str, Any],
    passages: list[dict[str, Any]],
) -> tuple[bool | None, float | None, list[int]]:
    """
    Evaluate whether retrieved passages overlap the ground-truth PDF page(s).
    Returns (retrieval_correct, retrieval_page_recall, retrieved_unique_pages).
    """
    retrieved_pages = sorted(
        {int(p) for passage in passages for p in passage.get("page_numbers", [])}
    )
    if question_item["expected_abstention"]:
        return None, None, retrieved_pages

    expected = set(int(p) for p in question_item.get("expected_pages", []))
    if not expected:
        return None, None, retrieved_pages

    overlap = expected.intersection(retrieved_pages)
    recall = round(len(overlap) / len(expected), 3)
    return len(overlap) > 0, recall, retrieved_pages


def score_citation(
    question_item: dict[str, Any],
    answer: str,
    passages: list[dict[str, Any]],
    abstention_detected: bool,
) -> tuple[float, list[int], list[int], str]:
    """
    Strictly score explicit [Page X] citations written INSIDE the answer.
    Never awards credit merely because the expected page existed in retrieval.

    Returns (citation_score, raw_cited_pages, fabricated_pages, reason).
    """
    raw_cited = _extract_raw_cited_pages(answer)
    retrieved_pages = {
        int(p) for passage in passages for p in passage.get("page_numbers", [])
    }
    fabricated = sorted(p for p in raw_cited if p not in retrieved_pages)

    if question_item["expected_abstention"]:
        if not abstention_detected:
            return 0.0, raw_cited, fabricated, "answered_ood_question"
        if not raw_cited:
            return 1.0, raw_cited, fabricated, "clean_abstention_no_citation"
        if fabricated:
            return 0.0, raw_cited, fabricated, "fabricated_citation_on_abstention"
        return 0.5, raw_cited, fabricated, "abstained_but_cited_retrieved_page"

    # Answerable question
    if not raw_cited:
        return 0.0, raw_cited, fabricated, "missing_inline_citation"
    if fabricated:
        return 0.0, raw_cited, fabricated, f"fabricated_page_citation_{fabricated}"

    expected = set(int(p) for p in question_item.get("expected_pages", []))
    exact_hits = expected.intersection(raw_cited)
    if exact_hits:
        return 1.0, raw_cited, fabricated, f"exact_expected_page_cited_{sorted(exact_hits)}"

    # Check whether any cited page belongs to a retrieved chunk that DOES contain
    # an expected page (e.g., citing chunk start page [Page 243] for chunk [243, 244]).
    chunk_hit = any(
        any(c in passage.get("page_numbers", []) for c in raw_cited)
        and any(e in passage.get("page_numbers", []) for e in expected)
        for passage in passages
    )
    if chunk_hit:
        return 0.5, raw_cited, fabricated, "cited_chunk_offset_page_not_exact_page"

    return 0.0, raw_cited, fabricated, "cited_wrong_page"


def detect_hallucination(
    question_item: dict[str, Any],
    answer: str,
    status: str,
    passages: list[dict[str, Any]],
    answer_score: float,
    matched_facts: list[str],
    abstention_detected: bool,
    fabricated_pages: list[int],
) -> tuple[bool, list[str]]:
    """
    Transparent heuristic hallucination detector.

    Flags:
    1. Out-of-document question answered instead of abstaining.
    2. Fabricated [Page X] citation not present in retrieved chunks.
    3. Answerable question answered (not abstained) with ZERO matched required
       facts (purely unsupported/wrong answer rather than an incomplete one).
    4. Specific numbers (values >= 10, excluding single digits/lists) introduced
       in the answer that do not appear anywhere in the retrieved passage text or
       page numbers.
    """
    if status == "error":
        return False, []

    reasons: list[str] = []

    if question_item["expected_abstention"] and not abstention_detected:
        reasons.append("answered_unanswerable_ood_question")

    if fabricated_pages:
        reasons.append(f"fabricated_page_citation:{fabricated_pages}")

    if (
        not question_item["expected_abstention"]
        and not abstention_detected
        and answer_score == 0.0
        and len(matched_facts) == 0
    ):
        reasons.append("unsupported_wrong_answer")

    # Check numbers >= 10 (e.g. "165", "2024", "45") not grounded in retrieved context
    if not abstention_detected and passages:
        context_blob = " ".join(p.get("text", "") for p in passages)
        context_pages = {
            str(pg) for p in passages for pg in p.get("page_numbers", [])
        }
        # Remove [Page X] tags before scanning answer numbers
        ans_no_cites = re.sub(
            r"\[(?:PDF\s+)?Pages?\s*[0-9,\s\-and]+\]", "", answer or "", flags=re.IGNORECASE
        )
        ans_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", ans_no_cites))
        context_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", context_blob)) | context_pages
        ungrounded_nums = sorted(
            n for n in ans_numbers
            if float(n) >= 10 and n not in context_numbers
        )
        if ungrounded_nums:
            reasons.append(f"ungrounded_numbers:{ungrounded_nums}")

    return len(reasons) > 0, reasons


# ---------------------------------------------------------------------------
# Baseline ("Before") Pipeline Builder for Real Retrieval Comparison
# ---------------------------------------------------------------------------
def build_baseline_index(pdf_path: Path) -> dict[str, Any]:
    """
    Reconstruct the original retrieval pipeline in memory (without overwriting
    data/index/):
    - Original word-based TF-IDF
    - 500-word chunks, 80-word overlap
    - NO repeating-header removal
    - NO section-aware chunking
    - Similarity threshold 0.06, NO relative-score filter
    """
    pages = extract_pages(pdf_path)
    chunks = chunk_pages(
        pages,
        chunk_size=config.CHUNK_SIZE,
        overlap=config.CHUNK_OVERLAP,
        strip_headers=False,
        section_aware=False,
    )
    texts = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        max_features=config.MAX_TFIDF_FEATURES,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(texts)
    return {
        "vectorizer": vectorizer,
        "tfidf_matrix": matrix,
        "chunks": chunks,
        "metadata": {"pipeline": "baseline_original"},
    }


# ---------------------------------------------------------------------------
# Resumable Load / Save Helpers
# ---------------------------------------------------------------------------
def load_questions(path: Path = QUESTIONS_PATH) -> list[dict[str, Any]]:
    """Load and validate the 25 test questions."""
    with path.open("r", encoding="utf-8") as f:
        questions = json.load(f)

    counts = {
        "easy": sum(1 for q in questions if q["category"] == "easy"),
        "hard": sum(1 for q in questions if q["category"] == "hard"),
        "out_of_document": sum(1 for q in questions if q["category"] == "out_of_document"),
    }
    print(
        f"Loaded {len(questions)} questions "
        f"(easy={counts['easy']}, hard={counts['hard']}, "
        f"out_of_document={counts['out_of_document']})."
    )
    return questions


def load_existing_results(path: Path = RESULTS_PATH) -> dict[str, dict[str, Any]]:
    """Load completed per-question results to enable resuming interrupted runs."""
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        items = payload.get("results", [])
        return {
            item["id"]: item
            for item in items
            if isinstance(item, dict) and item.get("status") != "error"
        }
    except Exception as exc:
        print(f"Warning: could not read existing results for resume ({exc}). Starting fresh.")
        return {}


def compute_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute all aggregate evaluation metrics transparently."""
    total = len(results)
    easy = [r for r in results if r["category"] == "easy"]
    hard = [r for r in results if r["category"] == "hard"]
    ood = [r for r in results if r["category"] == "out_of_document"]
    answerable = easy + hard

    def pct(num: int, den: int) -> float | None:
        return round((num / den) * 100.0, 2) if den else None

    def mean(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 4) if vals else None

    ret_times = [r["retrieval_time_s"] for r in results if r.get("retrieval_time_s") is not None]
    gen_times = [r["generation_time_s"] for r in results if r.get("generation_time_s") is not None]
    tot_times = [r["total_time_s"] for r in results if r.get("total_time_s") is not None]
    py_rams = [r["python_ram_mb"] for r in results if r.get("python_ram_mb") is not None]
    ol_rams = [r["ollama_ram_mb"] for r in results if r.get("ollama_ram_mb") is not None]

    ret_ok = [r for r in answerable if r.get("retrieval_correct") is True]
    cit_scores = [r["citation_score"] for r in answerable if r.get("citation_score") is not None]
    ans_scores = [r["answer_score"] for r in results]
    hallucinations = [r for r in results if r.get("hallucination_flag")]

    return {
        "total_questions": total,
        "overall_strict_accuracy_pct": pct(sum(1 for r in results if r["is_correct"]), total),
        "overall_mean_answer_score_pct": pct(sum(ans_scores), total) if total else None,
        "easy_strict_accuracy_pct": pct(sum(1 for r in easy if r["is_correct"]), len(easy)),
        "easy_mean_answer_score_pct": round((sum(r["answer_score"] for r in easy) / len(easy)) * 100, 2) if easy else None,
        "hard_strict_accuracy_pct": pct(sum(1 for r in hard if r["is_correct"]), len(hard)),
        "hard_mean_answer_score_pct": round((sum(r["answer_score"] for r in hard) / len(hard)) * 100, 2) if hard else None,
        "ood_rejection_accuracy_pct": pct(sum(1 for r in ood if r["abstention_correct"]), len(ood)),
        "retrieval_hit_rate_answerable_pct": pct(len(ret_ok), len(answerable)),
        "mean_citation_score_answerable_pct": round((sum(cit_scores) / len(cit_scores)) * 100, 2) if cit_scores else None,
        "hallucination_count": len(hallucinations),
        "hallucination_rate_pct": pct(len(hallucinations), total),
        "partial_credit_count": sum(1 for r in results if r["answer_score"] == 0.5),
        "avg_retrieval_time_s": mean(ret_times),
        "avg_generation_time_s": mean(gen_times),
        "avg_total_time_s": mean(tot_times),
        "avg_python_ram_mb": mean(py_rams),
        "avg_ollama_ram_mb": mean(ol_rams),
        "peak_python_ram_mb": round(max(py_rams), 2) if py_rams else None,
        "peak_ollama_ram_mb": round(max(ol_rams), 2) if ol_rams else None,
    }


def save_results_json(
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    path: Path = RESULTS_PATH,
) -> None:
    """Persist evaluation results and summary atomically-style to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": config.OLLAMA_MODEL,
        "endpoint": config.OLLAMA_GENERATE_URL,
        "config_snapshot": {
            "top_k": config.TOP_K,
            "similarity_threshold": config.SIMILARITY_THRESHOLD,
            "min_relative_score_ratio": config.MIN_RELATIVE_SCORE_RATIO,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "max_context_chars": config.MAX_CONTEXT_CHARS,
            "ollama_options": config.OLLAMA_OPTIONS,
        },
        "summary": summary,
        "results": results,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Worst Failures Selection & Before/After Comparison Export
# ---------------------------------------------------------------------------
def identify_worst_failures(
    results: list[dict[str, Any]],
    limit: int = 3,
) -> list[dict[str, Any]]:
    """
    Pick up to `limit` worst-performing questions objectively from actual scores:
    failed > hallucinated > lowest answer_score > lowest citation_score > missed retrieval.
    """
    non_perfect = [
        r for r in results
        if (not r["is_correct"]) or r["hallucination_flag"] or (r["citation_score"] < 1.0)
    ]
    ranked = sorted(
        non_perfect,
        key=lambda r: (
            1 if r["is_correct"] else 0,
            0 if r["hallucination_flag"] else 1,
            r["answer_score"],
            r["citation_score"] if r["citation_score"] is not None else 1.0,
            0 if (r["retrieval_correct"] is False) else 1,
        ),
    )

    failures: list[dict[str, Any]] = []
    for r in ranked[:limit]:
        reasons = []
        if r["category"] == "out_of_document" and not r["abstention_correct"]:
            reasons.append("Model failed to abstain on an out-of-document question.")
            fix = "Tighten abstention prompt and add keyword-agnostic verification / stricter post-check."
        elif r["retrieval_correct"] is False:
            reasons.append(
                f"Expected page(s) {r['expected_pages']} were not retrieved (got {r['retrieved_pages']})."
            )
            fix = "Improve chunking/section tagging around tables or increase TOP_K for this query class."
        elif r["abstention_detected"] and not r["expected_abstention"]:
            reasons.append("False abstention: model declined to answer despite answerable question.")
            fix = "Keep relevant passages centered around matching terms so the 1.5B model does not miss them."
        elif r["answer_score"] < 1.0:
            reasons.append(
                f"Incomplete/incorrect answer (score={r['answer_score']}). Missing facts: {r['missing_facts']}."
            )
            fix = "Ensure all relevant chunks (e.g., dual courses or full tables) fit within MAX_CONTEXT_CHARS."
        else:
            fix = "Prompt or post-process citations to map chunk offsets to exact page numbers."

        if r["hallucination_flag"]:
            reasons.append(f"Hallucination check triggered: {', '.join(r['hallucination_reasons'])}.")
        if r["citation_score"] is not None and r["citation_score"] < 1.0:
            reasons.append(f"Citation issue ({r['citation_reason']}).")

        failures.append(
            {
                "id": r["id"],
                "category": r["category"],
                "question": r["question"],
                "expected_answer": r["expected_answer"],
                "actual_answer": r["actual_answer"],
                "answer_score": r["answer_score"],
                "citation_score": r["citation_score"],
                "hallucination_flag": r["hallucination_flag"],
                "why_failed": " ".join(reasons) or "Minor scoring shortfall.",
                "recommended_correction": fix,
            }
        )
    return failures


def write_before_after_csv(
    questions: list[dict[str, Any]],
    after_results_by_id: dict[str, dict[str, Any]],
    after_index: dict[str, Any],
    path: Path = COMPARISON_CSV_PATH,
) -> dict[str, Any]:
    """
    Compare REAL retrieval metrics of the original pipeline (before) against
    the improved pipeline (after) across all 25 questions, and include real
    historical LLM notes where previously measured (never inventing prior scores).
    """
    print("\nBuilding baseline (before) retrieval index in memory for real comparison...")
    before_index = build_baseline_index(config.DEFAULT_PDF_PATH)

    rows: list[dict[str, Any]] = []
    before_ret_ok = 0
    after_ret_ok = 0
    before_ood_reject = 0
    after_ood_reject = 0
    answerable_n = 0
    ood_n = 0

    for q in questions:
        qid = q["id"]
        # BEFORE retrieval (original pipeline, threshold 0.06, no relative filter)
        b_passages = retrieve_passages(q["question"], before_index, top_k=config.TOP_K, min_score=0.0)
        b_top_score = b_passages[0]["score"] if b_passages else 0.0
        b_ret_ok, _, b_pages = score_retrieval(q, b_passages)
        b_thresh_reject = (not b_passages) or (b_top_score < 0.06)

        # AFTER retrieval (improved pipeline, threshold 0.07, relative filter 0.70)
        a_res = after_results_by_id.get(qid, {})
        a_passages = retrieve_passages(q["question"], after_index, top_k=config.TOP_K, min_score=0.0)
        a_top_score = a_passages[0]["score"] if a_passages else 0.0
        a_ret_ok = a_res.get("retrieval_correct")
        a_pages = a_res.get("retrieved_pages", sorted({int(p) for x in a_passages for p in x.get("page_numbers", [])}))
        a_thresh_reject = (not a_passages) or (a_top_score < config.SIMILARITY_THRESHOLD)

        if q["expected_abstention"]:
            ood_n += 1
            if b_thresh_reject:
                before_ood_reject += 1
            if a_thresh_reject:
                after_ood_reject += 1
        else:
            answerable_n += 1
            if b_ret_ok is True:
                before_ret_ok += 1
            if a_ret_ok is True:
                after_ret_ok += 1

        hist = HISTORICAL_LLM_NOTES.get(
            qid,
            {
                "historical_llm_status": "NOT_MEASURED",
                "historical_llm_note": "Historical LLM answer was not measured on the old pipeline.",
            },
        )

        rows.append(
            {
                "id": qid,
                "category": q["category"],
                "question": q["question"],
                "expected_pages": ";".join(str(p) for p in q["expected_pages"]),
                "before_top_score": b_top_score,
                "before_retrieved_pages": ";".join(str(p) for p in b_pages),
                "before_retrieval_correct": "" if b_ret_ok is None else b_ret_ok,
                "before_threshold_0_06_reject": b_thresh_reject,
                "after_top_score": a_top_score,
                "after_retrieved_pages": ";".join(str(p) for p in a_pages),
                "after_retrieval_correct": "" if a_ret_ok is None else a_ret_ok,
                "after_threshold_0_07_reject": a_thresh_reject,
                "after_answer_score": a_res.get("answer_score", ""),
                "after_is_correct": a_res.get("is_correct", ""),
                "after_abstention_correct": a_res.get("abstention_correct", ""),
                "after_total_time_s": a_res.get("total_time_s", ""),
                "before_llm_status": hist["historical_llm_status"],
                "before_llm_note": hist["historical_llm_note"],
            }
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "answerable_count": answerable_n,
        "ood_count": ood_n,
        "before_retrieval_hits": before_ret_ok,
        "before_retrieval_hit_rate_pct": round((before_ret_ok / answerable_n) * 100, 2) if answerable_n else 0.0,
        "after_retrieval_hits": after_ret_ok,
        "after_retrieval_hit_rate_pct": round((after_ret_ok / answerable_n) * 100, 2) if answerable_n else 0.0,
        "before_ood_threshold_rejects": before_ood_reject,
        "after_ood_threshold_rejects": after_ood_reject,
    }


def _fmt_metric(value: Any, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    return f"{value}{suffix}"


def _clean_md_cell(text: str, max_len: int = 120) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).replace("|", "\\|").strip()
    return (cleaned[:max_len] + "…") if len(cleaned) > max_len else cleaned


def write_markdown_report(
    summary: dict[str, Any],
    results: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    comparison_stats: dict[str, Any],
    path: Path = REPORT_PATH,
) -> None:
    """Write a complete, honest, GitHub-ready evaluation Markdown report."""
    lines: list[str] = [
        "# Systematic Evaluation Report — OnDevice AI Assistant",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Document:** `{config.DEFAULT_PDF_PATH.name}` (B.Tech AI & DS Curriculum, 350 PDF pages)",
        f"- **Model:** `{config.OLLAMA_MODEL}` via local Ollama (`{config.OLLAMA_BASE_URL}`)",
        f"- **Retrieval Settings:** `TOP_K={config.TOP_K}`, `SIMILARITY_THRESHOLD={config.SIMILARITY_THRESHOLD}`, `MIN_RELATIVE_SCORE_RATIO={config.MIN_RELATIVE_SCORE_RATIO}`, `MAX_CONTEXT_CHARS={config.MAX_CONTEXT_CHARS}`",
        "- **Cloud APIs Used:** None (100% local execution)",
        "",
        "---",
        "",
        "## 1. Summary Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Total Questions | {summary['total_questions']} (10 easy, 10 hard, 5 out-of-document) |",
        f"| Overall Strict Accuracy | {_fmt_metric(summary['overall_strict_accuracy_pct'], '%')} |",
        f"| Overall Mean Answer Score (with 0.5 partial credit) | {_fmt_metric(summary['overall_mean_answer_score_pct'], '%')} |",
        f"| Easy-Question Strict Accuracy | {_fmt_metric(summary['easy_strict_accuracy_pct'], '%')} (mean score: {_fmt_metric(summary['easy_mean_answer_score_pct'], '%')}) |",
        f"| Hard-Question Strict Accuracy | {_fmt_metric(summary['hard_strict_accuracy_pct'], '%')} (mean score: {_fmt_metric(summary['hard_mean_answer_score_pct'], '%')}) |",
        f"| Out-of-Document Rejection Accuracy | {_fmt_metric(summary['ood_rejection_accuracy_pct'], '%')} |",
        f"| Retrieval Hit Rate (Answerable) | {_fmt_metric(summary['retrieval_hit_rate_answerable_pct'], '%')} |",
        f"| Mean Citation Score (Answerable) | {_fmt_metric(summary['mean_citation_score_answerable_pct'], '%')} |",
        f"| Hallucination Rate (Heuristic) | {_fmt_metric(summary['hallucination_rate_pct'], '%')} ({summary['hallucination_count']}/{summary['total_questions']}) |",
        f"| Partial Credit Answers (`0.5`) | {summary['partial_credit_count']} |",
        f"| Average Retrieval Time | {_fmt_metric(summary['avg_retrieval_time_s'], ' s')} |",
        f"| Average Generation Time | {_fmt_metric(summary['avg_generation_time_s'], ' s')} |",
        f"| Average Total Response Time | {_fmt_metric(summary['avg_total_time_s'], ' s')} |",
        f"| Average Python Process RAM | {_fmt_metric(summary['avg_python_ram_mb'], ' MB')} (peak: {_fmt_metric(summary['peak_python_ram_mb'], ' MB')}) |",
        f"| Average Ollama Process RAM | {_fmt_metric(summary['avg_ollama_ram_mb'], ' MB')} (peak: {_fmt_metric(summary['peak_ollama_ram_mb'], ' MB')}) |",
        "",
        "---",
        "",
        "## 2. How Each Metric Is Calculated",
        "",
        "- **Answer Correctness Score (`0.0`, `0.5`, `1.0`):** Each answerable question defines required fact groups (verified directly against `curriculum.pdf`). Matching **100%** of groups without abstaining scores `1.0`; matching **≥50% and <100%** scores `0.5` (partial credit — never rounded to full marks); otherwise `0.0`. Out-of-document questions score `1.0` iff correctly abstained.",
        "- **Overall Strict Accuracy:** Percentage of all 25 questions with `is_correct = True` (`answer_score == 1.0` and `hallucination_flag == False` for answerable; `abstention_correct == True` and `hallucination_flag == False` for out-of-document).",
        "- **Retrieval Correctness:** For answerable questions, `True` if at least one retrieved passage contains at least one ground-truth PDF page number.",
        "- **Citation Correctness (`0.0`, `0.5`, `1.0`):** Requires explicit `[Page X]` citations *inside the generated answer*. `1.0` if an exact ground-truth page is cited with zero fabricated pages; `0.5` if a retrieved chunk offset page (e.g., chunk `[243, 244]` cited as `[Page 243]`) is cited; `0.0` if missing, wrong, or fabricated. Never awards credit simply because a page appeared in retrieved passages.",
        "- **Correct Abstention Detection:** Checks `abstained_threshold`, `abstained_model`, exact `NOT_FOUND_MESSAGE`, or explicit natural-language abstention phrases (e.g., `'not specified in the given PDF excerpts'`).",
        "- **Hallucination Detection (Heuristic):** Flags (a) answering an out-of-document question, (b) fabricated `[Page X]` citations not in retrieved passages, (c) non-abstained answerable responses with zero matched required facts (distinguishing wrong answers from incomplete ones), or (d) numeric values `>= 10` absent from retrieved passage text and page numbers.",
        "- **Memory Measurement:** `Python RAM` uses `psutil.Process(pid).memory_info().rss`. `Ollama RAM` sums RSS across visible local `ollama` and `llama-server` processes (Ollama 0.40+ runs the loaded model inside `llama-server.exe` on Windows).",
        "",
        "---",
        "",
        "## 3. Before vs. After Pipeline Comparison",
        "",
        "> **Honesty Note:** Retrieval metrics below are **newly measured on all 25 questions** for both the original baseline pipeline (in-memory) and the improved pipeline. Full 25-question historical **LLM accuracy** was **not** previously run on the old pipeline, so unmeasured prior LLM cells are explicitly labeled `NOT_MEASURED` in `before_after_comparison.csv`.",
        "",
        "| Dimension | Before (Original Pipeline) | After (Improved Pipeline) |",
        "| :--- | :--- | :--- |",
        "| Running-header removal | Disabled (343/350 repeating headers kept) | Enabled (dynamic strip, 343/350 pages) |",
        "| Chunking | 500w / 80w overlap, cross-course | 500w / 80w overlap, section-aware |",
        "| Similarity threshold | `0.06` | `0.07` |",
        "| Relative-score filter | None | `0.70` × `top_score` |",
        f"| Retrieval Hit Rate (20 answerable) | **{comparison_stats['before_retrieval_hit_rate_pct']}%** ({comparison_stats['before_retrieval_hits']}/{comparison_stats['answerable_count']}) | **{comparison_stats['after_retrieval_hit_rate_pct']}%** ({comparison_stats['after_retrieval_hits']}/{comparison_stats['answerable_count']}) |",
        f"| OOD Threshold-Only Rejections (5 OOD) | {comparison_stats['before_ood_threshold_rejects']}/{comparison_stats['ood_count']} | {comparison_stats['after_ood_threshold_rejects']}/{comparison_stats['ood_count']} |",
        "| Historical 25-Q LLM Accuracy | `NOT_MEASURED` (only 3 ad-hoc checks recorded) | " + _fmt_metric(summary['overall_strict_accuracy_pct'], '%') + " (strict, measured here) |",
        "",
        "---",
        "",
        "## 4. Three Worst Failures (From Actual Test Results)",
        "",
    ]

    if not failures:
        lines.append("No failures or scoring shortfalls were recorded.")
    else:
        for idx, f in enumerate(failures, start=1):
            lines.extend(
                [
                    f"### Failure {idx}: `{f['id']}` ({f['category']})",
                    f"- **Question:** {f['question']}",
                    f"- **Expected Answer:** {f['expected_answer']}",
                    f"- **Actual Answer:** {f['actual_answer']}",
                    f"- **Scores:** `answer_score={f['answer_score']}`, `citation_score={f['citation_score']}`, `hallucination_flag={f['hallucination_flag']}`",
                    f"- **Why It Failed:** {f['why_failed']}",
                    f"- **Recommended Correction:** {f['recommended_correction']}",
                    "",
                ]
            )

    lines.extend(
        [
            "---",
            "",
            "## 5. Per-Question Results",
            "",
            "| ID | Cat | Ans | Ret | Cit | Abst OK | Halluc | Total (s) | Py RAM | Ollama RAM | Expected Pages | Actual Answer (preview) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
        ]
    )

    for r in results:
        ret_str = "N/A" if r["retrieval_correct"] is None else ("✅" if r["retrieval_correct"] else "❌")
        abst_str = "✅" if r["abstention_correct"] else "❌"
        hall_str = "⚠️" if r["hallucination_flag"] else "—"
        pages_str = ",".join(str(p) for p in r["expected_pages"]) or "—"
        lines.append(
            f"| `{r['id']}` | {r['category']} | {r['answer_score']} | {ret_str} | "
            f"{r['citation_score']} | {abst_str} | {hall_str} | "
            f"{_fmt_metric(r['total_time_s'])} | {_fmt_metric(r['python_ram_mb'])} | "
            f"{_fmt_metric(r['ollama_ram_mb'])} | {pages_str} | "
            f"{_clean_md_cell(r['actual_answer'], 110)} |"
        )

    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# Main Evaluation Runner
# ---------------------------------------------------------------------------
def evaluate_single_question(
    q: dict[str, Any],
    index: dict[str, Any],
) -> dict[str, Any]:
    """Run one test question through app.answer_question() and score it."""
    res = app.answer_question(q["question"], index)
    answer = res["content"]
    status = res["status"]
    passages = res["passages"]
    metrics = res["metrics"]

    abstention_detected = detect_abstention(answer, status)
    abstention_correct = abstention_detected == bool(q["expected_abstention"])
    answer_score, matched_facts, missing_facts = score_answer(
        q, answer, status, abstention_detected
    )
    retrieval_correct, retrieval_recall, retrieved_pages = score_retrieval(q, passages)
    citation_score, raw_cited, fabricated_pages, citation_reason = score_citation(
        q, answer, passages, abstention_detected
    )
    hallucination_flag, hallucination_reasons = detect_hallucination(
        q,
        answer,
        status,
        passages,
        answer_score,
        matched_facts,
        abstention_detected,
        fabricated_pages,
    )

    is_correct = (
        (abstention_correct and not hallucination_flag)
        if q["expected_abstention"]
        else (answer_score == 1.0 and not hallucination_flag)
    )

    ollama_ram = get_ollama_ram_mb()
    python_ram = round(metrics["ram_mb"], 2) if metrics.get("ram_mb") is not None else get_python_ram_mb()

    return {
        "id": q["id"],
        "category": q["category"],
        "question": q["question"],
        "expected_answer": q["expected_answer"],
        "expected_pages": q["expected_pages"],
        "expected_abstention": q["expected_abstention"],
        "explanation": q["explanation"],
        "status": status,
        "actual_answer": answer,
        "retrieved_pages": retrieved_pages,
        "retrieved_passages": [
            {
                "chunk_id": p.get("chunk_id"),
                "section": p.get("section"),
                "page_numbers": p.get("page_numbers"),
                "score": p.get("score"),
            }
            for p in passages
        ],
        "top_similarity_score": passages[0]["score"] if passages else 0.0,
        "cited_pages": raw_cited,
        "fabricated_pages": fabricated_pages,
        "retrieval_correct": retrieval_correct,
        "retrieval_page_recall": retrieval_recall,
        "abstention_detected": abstention_detected,
        "abstention_correct": abstention_correct,
        "answer_score": answer_score,
        "matched_facts": matched_facts,
        "missing_facts": missing_facts,
        "citation_score": citation_score,
        "citation_reason": citation_reason,
        "hallucination_flag": hallucination_flag,
        "hallucination_reasons": hallucination_reasons,
        "is_correct": is_correct,
        "retrieval_time_s": round(metrics["retrieval_time"], 4) if metrics.get("retrieval_time") is not None else None,
        "generation_time_s": round(metrics["generation_time"], 4) if metrics.get("generation_time") is not None else None,
        "total_time_s": round(metrics["total_time"], 4) if metrics.get("total_time") is not None else None,
        "python_ram_mb": python_ram,
        "ollama_ram_mb": ollama_ram,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run resumable systematic evaluation for OnDevice AI Assistant."
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore any saved evaluation_results.json and re-run all 25 questions.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of uncompleted questions to evaluate this run.",
    )
    args = parser.parse_args()

    questions = load_questions(QUESTIONS_PATH)

    ollama_status = app.check_ollama_status()
    if not (ollama_status["running"] and ollama_status["model_available"]):
        print(f"ERROR: {ollama_status['error']}")
        raise SystemExit(1)

    print(f"Loading retrieval index from '{config.INDEX_DIR}'...")
    index = load_index(config.INDEX_DIR)

    existing_by_id = {} if args.fresh else load_existing_results(RESULTS_PATH)
    if existing_by_id:
        print(f"Resuming: found {len(existing_by_id)} already-completed question(s).")

    processed_now = 0
    results_by_id = dict(existing_by_id)

    for idx_num, q in enumerate(questions, start=1):
        qid = q["id"]
        if qid in results_by_id:
            print(f"[{idx_num}/{len(questions)}] {qid}: skipped (already completed).")
            continue

        if args.limit is not None and processed_now >= args.limit:
            print(f"Reached --limit {args.limit}; stopping cleanly (progress saved).")
            break

        print(f"[{idx_num}/{len(questions)}] Running {qid} ({q['category']}): {q['question']}")
        t0 = time.perf_counter()
        result = evaluate_single_question(q, index)
        results_by_id[qid] = result
        processed_now += 1

        # Save incrementally after every question so interruptions never lose progress.
        ordered_results = [results_by_id[item["id"]] for item in questions if item["id"] in results_by_id]
        summary = compute_summary(ordered_results)
        save_results_json(ordered_results, summary, RESULTS_PATH)

        elapsed = time.perf_counter() - t0
        print(
            f"    -> status={result['status']} | ans={result['answer_score']} | "
            f"ret={result['retrieval_correct']} | cit={result['citation_score']} | "
            f"abst_ok={result['abstention_correct']} | hall={result['hallucination_flag']} | "
            f"time={elapsed:.2f}s | py={result['python_ram_mb']}MB | "
            f"ollama={result['ollama_ram_mb']}MB"
        )

    ordered_results = [results_by_id[item["id"]] for item in questions if item["id"] in results_by_id]
    summary = compute_summary(ordered_results)
    save_results_json(ordered_results, summary, RESULTS_PATH)

    comparison_stats = write_before_after_csv(questions, results_by_id, index, COMPARISON_CSV_PATH)
    failures = identify_worst_failures(ordered_results, limit=3)
    write_markdown_report(summary, ordered_results, failures, comparison_stats, REPORT_PATH)

    print("\n" + "=" * 72)
    print("EVALUATION SUMMARY")
    print("=" * 72)
    print(f"  Completed Questions     : {summary['total_questions']} / {len(questions)}")
    print(f"  Overall Strict Accuracy : {_fmt_metric(summary['overall_strict_accuracy_pct'], '%')}")
    print(f"  Mean Answer Score       : {_fmt_metric(summary['overall_mean_answer_score_pct'], '%')}")
    print(f"  Easy Strict Accuracy    : {_fmt_metric(summary['easy_strict_accuracy_pct'], '%')}")
    print(f"  Hard Strict Accuracy    : {_fmt_metric(summary['hard_strict_accuracy_pct'], '%')}")
    print(f"  OOD Rejection Accuracy  : {_fmt_metric(summary['ood_rejection_accuracy_pct'], '%')}")
    print(f"  Retrieval Hit Rate      : {_fmt_metric(summary['retrieval_hit_rate_answerable_pct'], '%')}")
    print(f"  Mean Citation Score     : {_fmt_metric(summary['mean_citation_score_answerable_pct'], '%')}")
    print(f"  Hallucination Rate      : {_fmt_metric(summary['hallucination_rate_pct'], '%')} ({summary['hallucination_count']}/{summary['total_questions']})")
    print(f"  Avg Retrieval Time      : {_fmt_metric(summary['avg_retrieval_time_s'], ' s')}")
    print(f"  Avg Generation Time     : {_fmt_metric(summary['avg_generation_time_s'], ' s')}")
    print(f"  Avg Total Response Time : {_fmt_metric(summary['avg_total_time_s'], ' s')}")
    print(f"  Avg Python RAM          : {_fmt_metric(summary['avg_python_ram_mb'], ' MB')}")
    print(f"  Avg Ollama RAM          : {_fmt_metric(summary['avg_ollama_ram_mb'], ' MB')}")
    print("-" * 72)
    print(f"  Saved JSON   : {RESULTS_PATH}")
    print(f"  Saved CSV    : {COMPARISON_CSV_PATH}")
    print(f"  Saved Report : {REPORT_PATH}")
    print("=" * 72)


if __name__ == "__main__":
    main()
