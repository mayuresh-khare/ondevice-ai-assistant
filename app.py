"""
Streamlit web application for OnDevice AI Assistant.

A fully local, privacy-first Retrieval-Augmented Generation (RAG) interface:
1. Loads the pre-built TF-IDF retrieval index from data/index/ (cached in memory).
2. Retrieves the top-k relevant passages using ingest.retrieve_passages().
3. Sends the retrieved passages and question to a local Ollama model (qwen2.5:1.5b).
4. Enforces strict grounding so the assistant cites PDF pages or abstains.
5. Measures and displays real retrieval time, generation time, total time, and RAM.

Target environment: Windows | Python 3.13.5 | 8 GB RAM | Intel integrated graphics
"""

from __future__ import annotations

import csv
import html
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import psutil
import requests
import streamlit as st

import config
from ingest import load_index, retrieve_passages

# Page subtitle requested for the UI header
UI_SUBTITLE = "Private Academic Intelligence, Running Locally."

# Suggested starter questions grounded in data/curriculum.pdf topics
SUGGESTED_QUESTIONS = [
    "What is the minimum number of credits to be earned?",
    "What topics are covered in Machine Learning Unit I?",
    "What are the course objectives of Data Visualization (22AI701)?",
    "What is the duration of the B.Tech programme?",  # abstention test
]


# ---------------------------------------------------------------------------
# System & Utility Helpers
# ---------------------------------------------------------------------------
def get_process_ram_mb() -> float:
    """Return the current Python/Streamlit process RSS memory usage in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def format_pages(page_numbers: list[int]) -> str:
    """Format a list of 1-based PDF page numbers cleanly for display."""
    if not page_numbers:
        return "Unknown page"
    unique_pages = sorted(set(int(p) for p in page_numbers))
    if len(unique_pages) == 1:
        return f"Page {unique_pages[0]}"
    return "Pages " + ", ".join(str(p) for p in unique_pages)


def format_seconds(seconds: float | None) -> str:
    """Format elapsed duration cleanly in milliseconds or seconds."""
    if seconds is None:
        return "N/A"
    if seconds < 1.0:
        return f"{seconds * 1000:.0f} ms"
    return f"{seconds:.2f} s"


# ---------------------------------------------------------------------------
# Cached Index Loader & Ollama Health Check
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_cached_index(index_dir_str: str) -> dict[str, Any]:
    """
    Load the saved TF-IDF index once and reuse it across Streamlit reruns.
    Avoids disk reads and unnecessary memory churn on every question.
    """
    return load_index(index_dir_str)


def check_ollama_status() -> dict[str, Any]:
    """
    Verify that the local Ollama server is reachable and the configured model
    is downloaded locally. Never calls external or cloud services.
    """
    try:
        response = requests.get(config.OLLAMA_TAGS_URL, timeout=3)
        response.raise_for_status()
        payload = response.json()
    except requests.exceptions.ConnectionError:
        return {
            "running": False,
            "model_available": False,
            "error": (
                f"Cannot reach Ollama at {config.OLLAMA_BASE_URL}. "
                "Start the Ollama app or run `ollama serve` locally."
            ),
        }
    except requests.exceptions.Timeout:
        return {
            "running": False,
            "model_available": False,
            "error": "Timed out while checking the local Ollama server.",
        }
    except Exception as exc:
        return {
            "running": False,
            "model_available": False,
            "error": f"Unexpected error checking Ollama: {exc}",
        }

    models = payload.get("models", [])
    model_names = [m.get("name", "") for m in models if isinstance(m, dict)]

    # Match exact name (e.g. "qwen2.5:1.5b") or base tag prefix if ":latest" appears.
    target = config.OLLAMA_MODEL
    model_available = any(
        name == target or name == f"{target}:latest" for name in model_names
    )

    if not model_available:
        return {
            "running": True,
            "model_available": False,
            "error": (
                f"Ollama is running, but model '{target}' was not found locally. "
                f"Run `ollama pull {target}` first."
            ),
        }

    return {"running": True, "model_available": True, "error": None}


def _extract_verified_citations(
    answer: str,
    passages: list[dict[str, Any]],
) -> list[int]:
    """
    Extract PDF page numbers cited inside [Page X] / [Pages X, Y] markers in
    the model's answer, keeping ONLY numbers that actually appear in the
    retrieved passages (prevents displaying fabricated citations).
    """
    allowed_pages = {
        int(p) for passage in passages for p in passage.get("page_numbers", [])
    }
    cited: set[int] = set()
    for block in re.findall(r"\[(?:PDF\s+)?Pages?\s*([0-9,\s\-and]+)\]", answer, flags=re.IGNORECASE):
        for num in re.findall(r"\d+", block):
            page_num = int(num)
            if page_num in allowed_pages:
                cited.add(page_num)
    return sorted(cited)


# ---------------------------------------------------------------------------
# Prompt Construction & Local Ollama Generation
# ---------------------------------------------------------------------------
def build_grounded_prompt(
    question: str,
    passages: list[dict[str, Any]],
    max_context_chars: int = config.MAX_CONTEXT_CHARS,
) -> str:
    """
    Assemble the prompt sent to Ollama using only the retrieved document excerpts.
    Includes the detected course/section heading and exact 1-based PDF pages,
    and caps total excerpt length so inference stays lean on 8 GB RAM.
    """
    context_blocks: list[str] = []
    used_chars = 0

    for rank, passage in enumerate(passages, start=1):
        page_label = format_pages(passage.get("page_numbers", []))
        section = passage.get("section")
        section_part = f" | Section: {section}" if section else ""
        header = (
            f"--- Excerpt {rank} ({page_label}{section_part} | "
            f"Similarity: {passage.get('score', 0.0):.4f}) ---\n"
        )
        text = passage.get("text", "").strip()
        block = header + text

        remaining = max_context_chars - used_chars
        if remaining <= len(header) + 50:
            break

        if len(block) > remaining:
            # Trim gracefully at a word boundary to keep the prompt intact.
            trimmed_text = text[: max(0, remaining - len(header) - 3)].rsplit(" ", 1)[0]
            block = f"{header}{trimmed_text}..."

        context_blocks.append(block)
        used_chars += len(block) + 2

    context_text = "\n\n".join(context_blocks)
    return (
        "PDF EXCERPTS:\n"
        f"{context_text}\n\n"
        f"QUESTION: {question.strip()}\n\n"
        "Answer in complete sentence(s) using only the excerpts above, citing "
        "the supporting PDF page number(s) in square brackets (e.g., [Page 8]). "
        f"If the answer is not explicitly in the excerpts, say: {config.NOT_FOUND_MESSAGE}"
    )


def call_ollama_generate(prompt: str) -> tuple[str, float]:
    """
    Call the local Ollama /api/generate endpoint and return (response_text, seconds).
    Raises RuntimeError with a beginner-friendly message on failure.
    """
    payload = {
        "model": config.OLLAMA_MODEL,
        "system": config.SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": False,
        "keep_alive": config.OLLAMA_KEEP_ALIVE,
        "options": config.OLLAMA_OPTIONS,
    }

    start_time = time.perf_counter()
    try:
        response = requests.post(
            config.OLLAMA_GENERATE_URL,
            json=payload,
            timeout=config.OLLAMA_TIMEOUT_SECONDS,
        )
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            f"Could not connect to Ollama at {config.OLLAMA_GENERATE_URL}. "
            "Please make sure Ollama is running on your laptop."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            f"Ollama did not respond within {config.OLLAMA_TIMEOUT_SECONDS} seconds. "
            "Try asking a shorter question or closing heavy background apps."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Local request to Ollama failed: {exc}") from exc

    generation_time = time.perf_counter() - start_time

    if response.status_code != 200:
        detail = ""
        try:
            detail = response.json().get("error", "")
        except ValueError:
            detail = response.text[:200]
        raise RuntimeError(
            f"Ollama returned HTTP {response.status_code}"
            + (f": {detail}" if detail else ".")
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError("Ollama returned an invalid JSON response.") from exc

    answer = (data.get("response") or "").strip()
    if not answer:
        raise RuntimeError("Ollama returned an empty response.")

    return answer, generation_time


# ---------------------------------------------------------------------------
# End-to-End Local RAG Pipeline
# ---------------------------------------------------------------------------
def answer_question(question: str, index: dict[str, Any]) -> dict[str, Any]:
    """
    Retrieve top-k passages, enforce similarity threshold abstention, generate
    a grounded answer with local Ollama, and capture real timing/RAM metrics.
    """
    total_start = time.perf_counter()

    # Step 1: Retrieve top-k passages (use min_score=0.0 so we can inspect real scores).
    retrieval_start = time.perf_counter()
    passages = retrieve_passages(
        query=question,
        index=index,
        top_k=config.TOP_K,
        min_score=0.0,
    )
    retrieval_time = time.perf_counter() - retrieval_start

    top_score = passages[0]["score"] if passages else 0.0

    # Step 2: Threshold-based abstention (saves CPU inference on off-topic queries).
    if not passages or top_score < config.SIMILARITY_THRESHOLD:
        total_time = time.perf_counter() - total_start
        return {
            "role": "assistant",
            "content": config.NOT_FOUND_MESSAGE,
            "status": "abstained_threshold",
            "passages": passages,
            "metrics": {
                "retrieval_time": retrieval_time,
                "generation_time": 0.0,
                "total_time": total_time,
                "ram_mb": get_process_ram_mb(),
            },
            "error": None,
        }

    # Step 2b: Drop distant lower-scoring noise chunks relative to top_score.
    # This keeps prompt context focused for qwen2.5:1.5b and lowers CPU latency.
    relative_cutoff = top_score * config.MIN_RELATIVE_SCORE_RATIO
    filtered_passages = [
        p for p in passages if p.get("score", 0.0) >= relative_cutoff
    ] or [passages[0]]

    # Step 3: Build grounded prompt and call local Ollama model.
    prompt = build_grounded_prompt(question, filtered_passages)
    try:
        answer, generation_time = call_ollama_generate(prompt)
        status = (
            "abstained_model"
            if config.NOT_FOUND_MESSAGE.lower() in answer.lower()
            else "answered"
        )
        error_msg = None
    except RuntimeError as exc:
        answer = f"Unable to generate a local answer: {exc}"
        generation_time = None
        status = "error"
        error_msg = str(exc)

    total_time = time.perf_counter() - total_start

    return {
        "role": "assistant",
        "content": answer,
        "status": status,
        "passages": filtered_passages,
        "metrics": {
            "retrieval_time": retrieval_time,
            "generation_time": generation_time,
            "total_time": total_time,
            "ram_mb": get_process_ram_mb(),
        },
        "error": error_msg,
    }


# ---------------------------------------------------------------------------
# UI Styling & Rendering Helpers
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Apply a cohesive hybrid SaaS CSS design system (dark navy sidebar + light workspace)."""
    st.markdown(
        """
        <style>
        /* ---------------------------------------------------------------
         * 1. Design Tokens (System fonts only — zero external downloads)
         * --------------------------------------------------------------- */
        :root {
            /* Palette */
            --bg-navy: #0B1220;
            --bg-navy-secondary: #111C33;
            --border-navy: #1E2D4A;
            --bg-workspace: #F4F6F9;
            --bg-card: #FFFFFF;
            --bg-subtle: #F8FAFC;
            --border-light: #E2E8F0;
            --border-strong: #CBD5E1;

            /* Typography Colours */
            --text-primary: #0F172A;
            --text-secondary: #475569;
            --text-muted: #94A3B8;
            --text-on-navy: #F1F5F9;
            --text-on-navy-muted: #94A3B8;

            /* Accent & Semantic Colours */
            --accent-teal: #0D9488;
            --accent-teal-hover: #0F766E;
            --accent-teal-soft: rgba(13, 148, 136, 0.10);
            --accent-teal-border: rgba(13, 148, 136, 0.30);

            --status-success: #059669;
            --status-success-soft: rgba(5, 150, 105, 0.10);
            --status-success-border: rgba(5, 150, 105, 0.28);

            --status-warning: #D97706;
            --status-warning-soft: rgba(217, 119, 6, 0.10);
            --status-warning-border: rgba(217, 119, 6, 0.28);

            --status-error: #DC2626;
            --status-error-soft: rgba(220, 38, 38, 0.10);
            --status-error-border: rgba(220, 38, 38, 0.28);

            /* Typography & Layout */
            --font-sans: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
            --font-mono: "Cascadia Code", "Consolas", "Courier New", ui-monospace, monospace;
            --radius-sm: 6px;
            --radius-md: 10px;
            --radius-lg: 12px;
            --radius-pill: 999px;
            --shadow-subtle: 0 1px 2px rgba(15, 23, 42, 0.04);
        }

        /* ---------------------------------------------------------------
         * 2. Base Workspace & Typography
         * --------------------------------------------------------------- */
        html, body, [data-testid="stAppViewContainer"] {
            background-color: var(--bg-workspace);
            color: var(--text-primary);
            font-family: var(--font-sans);
        }

        header[data-testid="stHeader"] {
            background-color: var(--bg-workspace);
            border-bottom: 1px solid var(--border-light);
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1080px;
        }

        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3,
        [data-testid="stAppViewContainer"] h4 {
            color: var(--text-primary);
            font-family: var(--font-sans);
            letter-spacing: -0.015em;
        }

        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] li {
            color: var(--text-primary);
            line-height: 1.55;
        }

        [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] p {
            color: var(--text-secondary);
            font-size: 0.84rem;
        }

        [data-testid="stAppViewContainer"] code {
            font-family: var(--font-mono);
            font-size: 0.84em;
            background-color: #EEF2F6;
            color: var(--text-primary);
            padding: 0.12rem 0.36rem;
            border-radius: 4px;
            border: 1px solid var(--border-light);
        }

        /* ---------------------------------------------------------------
         * 3. Dark Navy Sidebar
         * --------------------------------------------------------------- */
        section[data-testid="stSidebar"] {
            background-color: var(--bg-navy);
            border-right: 1px solid var(--border-navy);
        }

        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 1.25rem;
            padding-bottom: 1.5rem;
        }

        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] h4 {
            color: var(--text-on-navy);
            font-weight: 600;
            letter-spacing: -0.01em;
        }

        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] li {
            color: var(--text-on-navy);
        }

        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: var(--text-on-navy-muted);
            font-size: 0.8rem;
            line-height: 1.45;
        }

        section[data-testid="stSidebar"] strong {
            color: #FFFFFF;
            font-weight: 600;
        }

        section[data-testid="stSidebar"] code {
            font-family: var(--font-mono);
            font-size: 0.8em;
            background-color: var(--bg-navy-secondary);
            color: #5EEAD4;
            border: 1px solid var(--border-navy);
            padding: 0.1rem 0.35rem;
            border-radius: 4px;
        }

        section[data-testid="stSidebar"] hr {
            border: none;
            border-top: 1px solid var(--border-navy);
            margin: 0.9rem 0;
        }

        /* Sidebar Alerts (high contrast on navy surface) */
        section[data-testid="stSidebar"] [data-testid="stAlert"] {
            background-color: var(--bg-navy-secondary);
            border: 1px solid var(--border-navy);
            border-radius: var(--radius-sm);
            padding: 0.55rem 0.75rem;
        }

        section[data-testid="stSidebar"] [data-testid="stAlert"] p {
            font-size: 0.83rem;
            color: var(--text-on-navy);
            margin: 0;
        }

        /* Sidebar Buttons */
        section[data-testid="stSidebar"] [data-testid="stButton"] > button {
            background-color: var(--bg-navy-secondary);
            color: var(--text-on-navy);
            border: 1px solid var(--border-navy);
            border-radius: var(--radius-sm);
            font-size: 0.86rem;
            font-weight: 500;
            padding: 0.45rem 0.85rem;
            box-shadow: none;
        }

        section[data-testid="stSidebar"] [data-testid="stButton"] > button:hover {
            background-color: #172540;
            border-color: var(--accent-teal);
            color: #FFFFFF;
        }

        section[data-testid="stSidebar"] [data-testid="stButton"] > button:focus-visible {
            outline: 2px solid var(--accent-teal);
            outline-offset: 1px;
        }

        /* Sidebar Metrics */
        section[data-testid="stSidebar"] [data-testid="stMetric"] {
            background-color: var(--bg-navy-secondary);
            border: 1px solid var(--border-navy);
            border-radius: var(--radius-md);
            padding: 0.75rem 0.9rem;
            box-shadow: none;
        }

        section[data-testid="stSidebar"] [data-testid="stMetricLabel"] p {
            color: var(--text-on-navy-muted);
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
            color: #FFFFFF;
            font-size: 1.25rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }

        /* Sidebar Collapse Control */
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapseButton"] button {
            color: var(--text-on-navy-muted);
        }

        /* Sidebar Brand & Active Navigation Pill */
        .sidebar-brand {
            padding: 0.1rem 0.15rem 0.35rem 0.15rem;
        }
        .sidebar-brand-title {
            color: #FFFFFF;
            font-size: 1.15rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.2;
        }
        .sidebar-brand-sub {
            color: var(--text-on-navy-muted);
            font-size: 0.76rem;
            margin: 0.2rem 0 0 0;
        }
        .sidebar-section-label {
            color: var(--text-on-navy-muted);
            font-size: 0.68rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin: 0.15rem 0 0.45rem 0;
        }
        .sidebar-status-card {
            background-color: var(--bg-navy-secondary);
            border: 1px solid var(--border-navy);
            border-radius: var(--radius-md);
            padding: 0.7rem 0.85rem;
            margin-bottom: 0.55rem;
        }
        .status-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            margin-right: 0.4rem;
            vertical-align: middle;
        }
        .dot-online { background-color: #10B981; }
        .dot-warn   { background-color: #F59E0B; }
        .dot-error  { background-color: #EF4444; }
        .sidebar-status-row {
            color: var(--text-on-navy);
            font-size: 0.82rem;
            font-weight: 500;
            margin: 0;
            line-height: 1.45;
        }
        .sidebar-status-meta {
            color: var(--text-on-navy-muted);
            font-size: 0.75rem;
            margin: 0.2rem 0 0 0;
        }
        section[data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"] {
            background-color: var(--accent-teal);
            border-color: var(--accent-teal);
            color: #FFFFFF;
            font-weight: 600;
        }
        section[data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"]:hover {
            background-color: var(--accent-teal-hover);
            border-color: var(--accent-teal-hover);
            color: #FFFFFF;
        }
        section[data-testid="stSidebar"] [data-testid="stButton"] > button {
            text-align: left;
            justify-content: flex-start;
        }

        /* Evidence Similarity Bar & Spotlight Cards */
        .sim-bar-track {
            width: 100%;
            height: 5px;
            background-color: var(--border-light);
            border-radius: var(--radius-pill);
            overflow: hidden;
            margin: 0.25rem 0 0.55rem 0;
        }
        .sim-bar-fill {
            height: 100%;
            background-color: var(--accent-teal);
            border-radius: var(--radius-pill);
        }
        .spotlight-card {
            display: flex;
            flex-direction: column;
            background-color: var(--bg-card);
            border: 1px solid var(--border-light);
            border-top: 3px solid var(--accent-teal);
            border-radius: var(--radius-md);
            padding: 0.95rem 1rem;
            margin-bottom: 0.75rem;
            box-shadow: var(--shadow-subtle);
            height: 162px;
            min-height: 162px;
            box-sizing: border-box;
        }
        .spotlight-rank {
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--accent-teal-hover);
            margin: 0 0 0.25rem 0;
        }
        .spotlight-name {
            font-size: 0.94rem;
            font-weight: 700;
            color: var(--text-primary);
            margin: 0 0 0.25rem 0;
            line-height: 1.3;
            min-height: 2.6em;
            overflow: hidden;
        }
        .spotlight-meta {
            font-size: 0.78rem;
            color: var(--text-secondary);
            margin: 0;
            line-height: 1.3;
        }
        .spotlight-score {
            font-size: 1.25rem;
            font-weight: 700;
            color: var(--text-primary);
            font-variant-numeric: tabular-nums;
            margin: auto 0 0 0;
            padding-top: 0.55rem;
        }
        .privacy-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.55rem 0;
            border-bottom: 1px solid var(--border-light);
            font-size: 0.88rem;
        }
        .privacy-row:last-child {
            border-bottom: none;
        }

        /* Sleek Centered Assistant Empty State */
        .assistant-empty {
            text-align: center;
            padding: 3.2rem 1rem 1.75rem 1rem;
            max-width: 720px;
            margin: 0 auto;
        }
        .assistant-pill-row {
            display: inline-flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: center;
            gap: 0.45rem;
            margin-bottom: 1rem;
        }
        .assistant-pill {
            display: inline-block;
            padding: 0.22rem 0.68rem;
            border-radius: var(--radius-pill);
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            background-color: var(--bg-card);
            color: var(--text-secondary);
            border: 1px solid var(--border-light);
        }
        .assistant-pill-accent {
            background-color: var(--accent-teal-soft);
            color: var(--accent-teal-hover);
            border-color: var(--accent-teal-border);
        }
        .assistant-heading {
            font-size: 2.05rem;
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: -0.025em;
            line-height: 1.18;
            margin: 0 0 0.55rem 0;
        }
        .assistant-sub {
            font-size: 0.98rem;
            color: var(--text-secondary);
            line-height: 1.5;
            margin: 0 auto;
            max-width: 540px;
        }
        .assistant-prompts-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--text-secondary);
            margin: 1.35rem 0 0.6rem 0;
        }
        .assistant-pipeline {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
            margin: 1.35rem auto 0 auto;
            color: var(--text-muted);
            font-size: 0.76rem;
            font-weight: 500;
        }
        .assistant-step {
            background-color: var(--bg-card);
            border: 1px solid var(--border-light);
            border-radius: var(--radius-pill);
            padding: 0.24rem 0.7rem;
            color: var(--text-secondary);
        }
        .assistant-step b {
            color: var(--accent-teal-hover);
            font-weight: 700;
            margin-right: 0.2rem;
        }
        @media (max-width: 768px) {
            .assistant-empty {
                padding: 1.75rem 0.5rem 1.1rem 0.5rem;
            }
            .assistant-heading {
                font-size: 1.55rem;
            }
        }

        /* ---------------------------------------------------------------
         * 4. Header & Branding
         * --------------------------------------------------------------- */
        .hero-card {
            background-color: var(--bg-card);
            border: 1px solid var(--border-light);
            border-left: 4px solid var(--accent-teal);
            border-radius: var(--radius-lg);
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.25rem;
            box-shadow: var(--shadow-subtle);
        }

        .brand-eyebrow {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--accent-teal);
            margin-bottom: 0.3rem;
        }

        .hero-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: var(--text-primary);
            margin: 0;
            line-height: 1.22;
            letter-spacing: -0.02em;
        }

        .hero-subtitle {
            font-size: 0.96rem;
            color: var(--text-secondary);
            margin: 0.35rem 0 0 0;
            line-height: 1.45;
        }

        /* ---------------------------------------------------------------
         * 5. Primary & Secondary Buttons (Main Workspace)
         * --------------------------------------------------------------- */
        [data-testid="stMain"] [data-testid="stButton"] > button {
            background-color: var(--bg-card);
            color: var(--text-primary);
            border: 1px solid var(--border-light);
            border-radius: var(--radius-md);
            font-family: var(--font-sans);
            font-size: 0.88rem;
            font-weight: 500;
            padding: 0.65rem 0.95rem;
            box-shadow: var(--shadow-subtle);
            text-align: left;
            justify-content: flex-start;
        }

        [data-testid="stMain"] [data-testid="stButton"] > button:hover {
            border-color: var(--accent-teal);
            background-color: var(--accent-teal-soft);
            color: var(--text-primary);
        }

        [data-testid="stMain"] [data-testid="stButton"] > button:focus-visible {
            outline: 2px solid var(--accent-teal);
            outline-offset: 1px;
        }

        [data-testid="stMain"] [data-testid="stButton"] > button[kind="primary"] {
            background-color: var(--accent-teal-hover);
            border-color: var(--accent-teal-hover);
            color: #FFFFFF;
            font-weight: 600;
            justify-content: center;
        }

        [data-testid="stMain"] [data-testid="stButton"] > button[kind="primary"] p,
        [data-testid="stMain"] [data-testid="stButton"] > button[kind="primary"] span {
            color: #FFFFFF !important;
        }

        [data-testid="stMain"] [data-testid="stButton"] > button[kind="primary"]:hover {
            background-color: #115E59;
            border-color: #115E59;
            color: #FFFFFF;
        }

        [data-testid="stMain"] [data-testid="stButton"] > button[kind="primary"]:hover p,
        [data-testid="stMain"] [data-testid="stButton"] > button[kind="primary"]:hover span {
            color: #FFFFFF !important;
        }

        /* ---------------------------------------------------------------
         * 6. Information & Answer Cards
         * --------------------------------------------------------------- */
        .info-card,
        .answer-panel {
            background-color: var(--bg-card);
            border: 1px solid var(--border-light);
            border-radius: var(--radius-lg);
            padding: 1.15rem 1.35rem;
            margin-bottom: 1.1rem;
            box-shadow: var(--shadow-subtle);
            color: var(--text-primary);
            font-size: 0.93rem;
            line-height: 1.6;
        }

        .info-card strong {
            color: var(--text-primary);
            font-weight: 600;
        }

        /* ---------------------------------------------------------------
         * 7. Status Badges
         * --------------------------------------------------------------- */
        .status-badge {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: var(--radius-pill);
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            text-transform: uppercase;
            margin-bottom: 0.55rem;
            border: 1px solid transparent;
        }

        .badge-answered {
            background-color: var(--status-success-soft);
            color: var(--status-success);
            border-color: var(--status-success-border);
        }

        .badge-abstained {
            background-color: var(--status-warning-soft);
            color: var(--status-warning);
            border-color: var(--status-warning-border);
        }

        .badge-error {
            background-color: var(--status-error-soft);
            color: var(--status-error);
            border-color: var(--status-error-border);
        }

        .badge-teal {
            background-color: var(--accent-teal-soft);
            color: var(--accent-teal-hover);
            border-color: var(--accent-teal-border);
        }

        /* ---------------------------------------------------------------
         * 8. Chat Messages (User & Assistant)
         * --------------------------------------------------------------- */
        div[data-testid="stChatMessage"] {
            background-color: var(--bg-card);
            border: 1px solid var(--border-light);
            border-radius: var(--radius-lg);
            padding: 1.05rem 1.25rem;
            margin-bottom: 0.9rem;
            box-shadow: var(--shadow-subtle);
        }

        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            background-color: var(--bg-subtle);
            border-color: var(--border-strong);
        }

        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
            background-color: var(--bg-card);
            border-color: var(--border-light);
            border-left: 3px solid var(--accent-teal);
        }

        /* ---------------------------------------------------------------
         * 9. Main Workspace Metrics
         * --------------------------------------------------------------- */
        [data-testid="stMain"] [data-testid="stMetric"] {
            background-color: var(--bg-subtle);
            border: 1px solid var(--border-light);
            border-radius: var(--radius-md);
            padding: 0.65rem 0.85rem;
            box-shadow: none;
        }

        [data-testid="stMain"] [data-testid="stMetricLabel"] p {
            color: var(--text-secondary);
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        [data-testid="stMain"] [data-testid="stMetricValue"] {
            color: var(--text-primary);
            font-size: 1.15rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }

        /* ---------------------------------------------------------------
         * 10. Supporting Evidence Expanders
         * --------------------------------------------------------------- */
        div[data-testid="stExpander"] {
            background-color: var(--bg-card);
            border: 1px solid var(--border-light);
            border-radius: var(--radius-md);
            margin-top: 0.75rem;
            overflow: hidden;
            box-shadow: none;
        }

        div[data-testid="stExpander"] summary {
            background-color: var(--bg-subtle);
            color: var(--text-primary);
            font-weight: 600;
            font-size: 0.86rem;
            padding: 0.65rem 0.9rem;
        }

        div[data-testid="stExpander"] summary:hover {
            color: var(--accent-teal-hover);
        }

        div[data-testid="stExpanderDetails"] {
            padding: 0.85rem 1rem;
            border-top: 1px solid var(--border-light);
        }

        .passage-meta {
            font-size: 0.78rem;
            color: var(--text-secondary);
            margin-bottom: 0.4rem;
            line-height: 1.45;
        }

        /* ---------------------------------------------------------------
         * 11. Chat Input Dock
         * --------------------------------------------------------------- */
        div[data-testid="stBottom"],
        div[data-testid="stBottom"] > div {
            background-color: var(--bg-workspace);
            border-top: 1px solid var(--border-light);
        }

        div[data-testid="stChatInput"] {
            background-color: var(--bg-card);
            border: 1px solid var(--border-strong);
            border-radius: var(--radius-md);
            box-shadow: var(--shadow-subtle);
        }

        div[data-testid="stChatInput"]:focus-within {
            border-color: var(--accent-teal);
            box-shadow: 0 0 0 1px var(--accent-teal);
        }

        div[data-testid="stChatInput"] textarea {
            font-family: var(--font-sans);
            font-size: 0.92rem;
            color: var(--text-primary);
        }

        div[data-testid="stChatInput"] button {
            color: var(--accent-teal);
        }

        div[data-testid="stChatInput"] button:hover {
            color: var(--accent-teal-hover);
        }

        /* ---------------------------------------------------------------
         * 12. Responsive Adjustments
         * --------------------------------------------------------------- */
        @media (max-width: 768px) {
            .block-container {
                padding-top: 1.25rem;
                padding-left: 1rem;
                padding-right: 1rem;
            }

            .hero-card {
                padding: 1rem 1.15rem;
            }

            .hero-title {
                font-size: 1.4rem;
            }

            .hero-subtitle {
                font-size: 0.88rem;
            }

            div[data-testid="stChatMessage"] {
                padding: 0.85rem 0.95rem;
            }

            [data-testid="stMain"] [data-testid="stMetricValue"] {
                font-size: 1rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Navigation Constants & Read-Only Data Loaders
# ---------------------------------------------------------------------------
NAV_SECTIONS = [
    "Assistant",
    "Document Library",
    "Evaluation Insights",
    "University Index",
    "System & Privacy",
]

EVALUATION_RESULTS_PATH: Path = config.EVALUATION_DIR / "evaluation_results.json"
COMPARISON_CSV_PATH: Path = config.EVALUATION_DIR / "before_after_comparison.csv"
UNIVERSITY_JSON_PATH: Path = config.UNIVERSITY_RESEARCH_DIR / "university_research.json"


def get_ollama_runner_ram_mb() -> float | None:
    """
    Read-only RSS memory sum (MB) for visible local Ollama and llama-server
    processes (Ollama 0.40+ runs the loaded model inside llama-server.exe).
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
    return round(total_bytes / (1024 * 1024), 1) if found else None


@st.cache_data(show_spinner=False)
def load_evaluation_data(path_str: str) -> tuple[dict[str, Any] | None, str | None]:
    """Load evaluation/evaluation_results.json read-only with safe error handling."""
    path = Path(path_str)
    if not path.is_file():
        return None, f"Evaluation results file not found: `{path}`"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "summary" not in payload or "results" not in payload:
            return None, "Evaluation JSON is missing required 'summary' or 'results' keys."
        return payload, None
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return None, f"Failed to read evaluation JSON: {exc}"


@st.cache_data(show_spinner=False)
def load_comparison_csv(path_str: str) -> tuple[list[dict[str, str]] | None, str | None]:
    """Load evaluation/before_after_comparison.csv read-only with safe error handling."""
    path = Path(path_str)
    if not path.is_file():
        return None, f"Comparison CSV not found: `{path}`"
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return None, "Comparison CSV is empty."
        return rows, None
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        return None, f"Failed to read comparison CSV: {exc}"


@st.cache_data(show_spinner=False)
def load_university_data(path_str: str) -> tuple[dict[str, Any] | None, str | None]:
    """Load university_research/university_research.json read-only with safe error handling."""
    path = Path(path_str)
    if not path.is_file():
        return None, f"University research JSON not found: `{path}`"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "universities" not in payload:
            return None, "University JSON is missing required 'universities' key."
        return payload, None
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return None, f"Failed to read university research JSON: {exc}"


def render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a consistent minimal institutional header card for each section."""
    st.markdown(
        f'<div class="hero-card">'
        f'<span class="brand-eyebrow">{html.escape(eyebrow)}</span>'
        f'<p class="hero-title">{html.escape(title)}</p>'
        f'<p class="hero-subtitle">{html.escape(subtitle)}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar Navigation & Persistent Controls
# ---------------------------------------------------------------------------
def render_sidebar(
    index: dict[str, Any] | None,
    index_error: str | None,
    ollama_status: dict[str, Any],
) -> None:
    """Render dark navy sidebar with 5-section navigation and live runtime summary."""
    with st.sidebar:
        st.markdown(
            f'<div class="sidebar-brand">'
            f'<p class="sidebar-brand-title">{html.escape(config.APP_TITLE)}</p>'
            f'<p class="sidebar-brand-sub">Local Academic RAG • Zero Cloud APIs</p>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown('<p class="sidebar-section-label">Navigation</p>', unsafe_allow_html=True)

        current_section = st.session_state.get("active_section", "Assistant")
        for section in NAV_SECTIONS:
            is_active = section == current_section
            if st.button(
                section,
                key=f"nav_{section.lower().replace(' ', '_').replace('&', 'and')}",
                width="stretch",
                type="primary" if is_active else "secondary",
            ):
                if section != current_section:
                    st.session_state["active_section"] = section
                    st.rerun()

        st.divider()
        st.markdown('<p class="sidebar-section-label">Local Runtime</p>', unsafe_allow_html=True)

        if ollama_status.get("running") and ollama_status.get("model_available"):
            dot_class = "dot-online"
            status_label = "Ollama Online • Ready"
        elif ollama_status.get("running"):
            dot_class = "dot-warn"
            status_label = "Model Missing Locally"
        else:
            dot_class = "dot-error"
            status_label = "Ollama Offline"

        doc_line = (
            f"{index.get('metadata', {}).get('source_file', 'Indexed')} • "
            f"{len(index.get('chunks', []))} chunks"
            if index is not None
            else "Index not loaded"
        )
        ram_mb = get_process_ram_mb()

        st.markdown(
            f'<div class="sidebar-status-card">'
            f'<p class="sidebar-status-row">'
            f'<span class="status-dot {dot_class}"></span>{html.escape(status_label)}'
            f"</p>"
            f'<p class="sidebar-status-meta">Model: {html.escape(config.OLLAMA_MODEL)}</p>'
            f'<p class="sidebar-status-meta">Doc: {html.escape(doc_line)}</p>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.metric("App Process RAM", f"{ram_mb:.1f} MB")

        if st.button("Refresh Runtime Status", width="stretch", key="btn_refresh_status"):
            st.session_state["ollama_status"] = check_ollama_status()
            st.rerun()

        st.divider()
        chat_count = sum(1 for m in st.session_state.get("messages", []) if m.get("role") == "user")
        st.caption(f"Conversation turns in session: {chat_count}")
        if st.button("Clear Chat", width="stretch", type="secondary", key="btn_clear_chat"):
            st.session_state["messages"] = []
            st.session_state["pending_question"] = None
            st.rerun()


# ---------------------------------------------------------------------------
# View 1: Assistant (Preserves Full Local RAG Chat Experience)
# ---------------------------------------------------------------------------
def render_assistant_details(message: dict[str, Any]) -> None:
    """Render status badge, answer, citations, telemetry, and expandable evidence."""
    status = message.get("status", "answered")
    if status == "answered":
        st.markdown(
            '<span class="status-badge badge-answered">Grounded Answer</span>',
            unsafe_allow_html=True,
        )
        st.markdown(message["content"])
        passages_for_cite = message.get("passages", [])
        if passages_for_cite:
            verified_cited = _extract_verified_citations(
                message["content"], passages_for_cite
            )
            if verified_cited:
                st.caption(
                    f"**Verified page citation(s) in answer:** "
                    f"{format_pages(verified_cited)}"
                )
            else:
                st.caption(
                    "No explicit `[Page X]` citation was included in the generated "
                    "answer. Expand the supporting passages below to verify the exact "
                    "PDF page numbers."
                )
    elif status == "abstained_threshold":
        st.markdown(
            '<span class="status-badge badge-abstained">'
            "Not Found • Below Similarity Threshold"
            "</span>",
            unsafe_allow_html=True,
        )
        st.warning(message["content"])
    elif status == "abstained_model":
        st.markdown(
            '<span class="status-badge badge-abstained">'
            "Not Found in Retrieved Passages"
            "</span>",
            unsafe_allow_html=True,
        )
        st.warning(message["content"])
    else:
        st.markdown(
            '<span class="status-badge badge-error">Local Runtime Error</span>',
            unsafe_allow_html=True,
        )
        st.error(message["content"])

    metrics = message.get("metrics")
    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Retrieval Time", format_seconds(metrics.get("retrieval_time")))
        c2.metric("Generation Time", format_seconds(metrics.get("generation_time")))
        c3.metric("Total Response", format_seconds(metrics.get("total_time")))
        ram_val = metrics.get("ram_mb")
        c4.metric("Process RAM", f"{ram_val:.1f} MB" if ram_val is not None else "N/A")

    passages = message.get("passages", [])
    if passages:
        label_prefix = (
            "View Supporting Passages"
            if status == "answered"
            else "View Retrieved Passages (for Transparency)"
        )
        with st.expander(f"{label_prefix} ({len(passages)})", expanded=False):
            st.caption(
                "Page numbers are original 1-based PDF page numbers and may differ "
                "from printed footer page numbers."
            )
            for rank, passage in enumerate(passages, start=1):
                page_label = format_pages(passage.get("page_numbers", []))
                score = float(passage.get("score", 0.0))
                chunk_id = passage.get("chunk_id", "?")
                word_count = passage.get("word_count", "?")
                source_file = passage.get("source_file", "")
                section = passage.get("section") or "General"
                # Scale bar relative to 0.35 cosine similarity (realistic TF-IDF ceiling)
                bar_pct = max(0, min(100, int((score / 0.35) * 100)))

                st.markdown(
                    f"**Passage {rank} — {html.escape(page_label)}**  \n"
                    f'<div class="passage-meta">'
                    f"Source: {html.escape(str(source_file))} • "
                    f"Section: {html.escape(str(section))} • "
                    f"Similarity: <strong>{score:.4f}</strong> • "
                    f"Chunk {html.escape(str(chunk_id))} • {html.escape(str(word_count))} words"
                    f"</div>"
                    f'<div class="sim-bar-track">'
                    f'<div class="sim-bar-fill" style="width: {bar_pct}%;"></div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.write(passage.get("text", ""))
                if rank < len(passages):
                    st.divider()
    elif status.startswith("abstained"):
        st.caption("No document passages matched the query terms.")


def render_welcome_and_suggestions(index: dict[str, Any] | None = None) -> None:
    """Display a clean, minimal SaaS empty state and starter prompts."""
    meta = index.get("metadata", {}) if index else {}
    source_file = meta.get("source_file", "Indexed PDF")
    pages = meta.get("non_empty_pages")
    chunks = meta.get("total_chunks")
    doc_chip = (
        f"{source_file} · {pages} pages · {chunks} chunks"
        if pages and chunks
        else str(source_file)
    )

    st.markdown(
        f'<div class="assistant-empty">'
        f'<div class="assistant-pill-row">'
        f'<span class="assistant-pill assistant-pill-accent">100% Local · Offline</span>'
        f'<span class="assistant-pill">{html.escape(config.OLLAMA_MODEL)}</span>'
        f'<span class="assistant-pill">{html.escape(doc_chip)}</span>'
        f"</div>"
        f'<p class="assistant-heading">What would you like to know?</p>'
        f'<p class="assistant-sub">'
        f"Ask questions about your indexed academic PDF and get grounded answers "
        f"with verified page citations."
        f"</p>"
        f'<div class="assistant-pipeline">'
        f'<span class="assistant-step"><b>01</b>TF-IDF Retrieve</span>'
        f"<span>→</span>"
        f'<span class="assistant-step"><b>02</b>Local Ollama</span>'
        f"<span>→</span>"
        f'<span class="assistant-step"><b>03</b>Cite &amp; Verify</span>'
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    _, center_col, _ = st.columns([0.6, 8.8, 0.6])
    with center_col:
        st.markdown(
            '<p class="assistant-prompts-label">Try asking</p>',
            unsafe_allow_html=True,
        )
        cols = st.columns(2)
        for idx, suggestion in enumerate(SUGGESTED_QUESTIONS):
            with cols[idx % 2]:
                if st.button(suggestion, key=f"suggestion_{idx}", width="stretch"):
                    st.session_state["pending_question"] = suggestion
                    st.rerun()


def render_assistant_view(index: dict[str, Any] | None, index_error: str | None) -> None:
    """Render the default local RAG question-answering assistant view."""
    if index is None:
        render_page_header(
            "On-Device Workspace • Local RAG",
            config.APP_TITLE,
            UI_SUBTITLE,
        )
        st.error(index_error or "The retrieval index is not available.")
        return

    is_empty = not st.session_state["messages"] and not st.session_state["pending_question"]
    if is_empty:
        render_welcome_and_suggestions(index)
    else:
        render_page_header(
            "On-Device Workspace • Local RAG",
            config.APP_TITLE,
            UI_SUBTITLE,
        )

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_assistant_details(msg)

    typed_question = st.chat_input("Ask a question about the indexed PDF...")
    pending_question = st.session_state.pop("pending_question", None)
    st.session_state["pending_question"] = None
    active_question = (typed_question or pending_question or "").strip()

    if active_question:
        user_msg = {"role": "user", "content": active_question}
        st.session_state["messages"].append(user_msg)
        with st.chat_message("user"):
            st.markdown(active_question)

        with st.chat_message("assistant"):
            with st.spinner(
                f"Retrieving passages and querying local {config.OLLAMA_MODEL}..."
            ):
                result = answer_question(active_question, index)
            render_assistant_details(result)

        st.session_state["messages"].append(result)

        if result["status"] == "error":
            st.session_state["ollama_status"] = check_ollama_status()


# ---------------------------------------------------------------------------
# View 2: Document Library (Real Indexed Chunks & Metadata)
# ---------------------------------------------------------------------------
def render_document_library_view(
    index: dict[str, Any] | None,
    index_error: str | None,
) -> None:
    """Display indexed PDF metadata, section coverage, and searchable chunk explorer."""
    render_page_header(
        "Document Library • TF-IDF Index",
        "Indexed Academic Corpus",
        "Inspect the real locally indexed document, detected course sections, and chunked passages.",
    )

    if index is None:
        st.error(index_error or "No retrieval index is loaded from data/index/.")
        st.code("python ingest.py --pdf data/curriculum.pdf", language="powershell")
        return

    meta = index.get("metadata", {})
    chunks: list[dict[str, Any]] = index.get("chunks", [])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Source File", meta.get("source_file", "Unknown"))
    c2.metric("Indexed Pages", str(meta.get("non_empty_pages", "N/A")))
    c3.metric("Total Chunks", str(meta.get("total_chunks", len(chunks))))
    c4.metric("Vocabulary Size", f"{meta.get('vocab_size', 0):,}")

    st.markdown(
        '<div class="info-card">'
        f"<strong>Index Configuration:</strong> "
        f"Chunk size <code>{meta.get('chunk_size', config.CHUNK_SIZE)} words</code> · "
        f"Overlap <code>{meta.get('overlap', config.CHUNK_OVERLAP)} words</code> · "
        f"Document words <code>{meta.get('total_document_words', 'N/A')}</code> · "
        f"Chunk words (incl. overlap) <code>{meta.get('total_chunk_words', 'N/A')}</code> · "
        f"Matrix shape <code>{meta.get('matrix_shape', 'N/A')}</code>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Section distribution chart
    section_counts = Counter(c.get("section") or "General" for c in chunks)
    st.subheader(f"Top Indexed Sections ({len(section_counts)} detected)")
    top_sections = dict(section_counts.most_common(12))
    if top_sections:
        st.bar_chart(top_sections, horizontal=True, color="#0D9488")

    # Interactive search & section filter over real chunks
    st.subheader("Browse Indexed Chunks")
    fcol1, fcol2 = st.columns([2, 1])
    with fcol1:
        keyword = st.text_input(
            "Filter chunks by keyword",
            placeholder="e.g., 22AI503, Machine Learning, 165, Data Visualization",
            key="doc_lib_search",
        ).strip()
    with fcol2:
        all_sections = ["All Sections"] + sorted(section_counts.keys())
        selected_section = st.selectbox("Section", all_sections, key="doc_lib_section")

    filtered = chunks
    if selected_section != "All Sections":
        filtered = [c for c in filtered if (c.get("section") or "General") == selected_section]
    if keyword:
        kw_lower = keyword.lower()
        filtered = [
            c for c in filtered
            if kw_lower in c.get("text", "").lower()
            or kw_lower in (c.get("section") or "").lower()
        ]

    st.caption(f"Showing {min(len(filtered), 20)} of {len(filtered)} matching chunk(s).")
    if not filtered:
        st.info("No indexed chunks matched your current filter.")
        return

    for chunk in filtered[:20]:
        page_label = format_pages(chunk.get("page_numbers", []))
        sec = chunk.get("section") or "General"
        cid = chunk.get("chunk_id", "?")
        wc = chunk.get("word_count", "?")
        with st.expander(f"Chunk {cid} — {page_label} • {sec} ({wc} words)", expanded=False):
            st.caption(
                f"Source: `{chunk.get('source_file', '')}` • Original 1-based PDF page(s): "
                f"{chunk.get('page_numbers', [])}"
            )
            st.write(chunk.get("text", ""))


# ---------------------------------------------------------------------------
# View 3: Evaluation Insights (Real Part B Benchmark Data)
# ---------------------------------------------------------------------------
def render_evaluation_view() -> None:
    """Display real Part B 25-question evaluation metrics, charts, and results."""
    render_page_header(
        "Evaluation Insights • Part B Benchmark",
        "Systematic Evaluation Results",
        "Real measured performance across 25 PDF-verified questions (10 easy, 10 hard, 5 out-of-document).",
    )

    data, err = load_evaluation_data(str(EVALUATION_RESULTS_PATH))
    if err or data is None:
        st.warning(err or "Evaluation results are unavailable.")
        st.code("python evaluation.py", language="powershell")
        return

    summary = data.get("summary", {})
    results: list[dict[str, Any]] = data.get("results", [])

    # Primary KPI row — honest measured metrics
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Overall Strict Accuracy", f"{summary.get('overall_strict_accuracy_pct', 'N/A')}%")
    k2.metric("Retrieval Hit Rate", f"{summary.get('retrieval_hit_rate_answerable_pct', 'N/A')}%")
    k3.metric("OOD Rejection Rate", f"{summary.get('ood_rejection_accuracy_pct', 'N/A')}%")
    k4.metric(
        "Hallucination Rate",
        f"{summary.get('hallucination_rate_pct', 'N/A')}%",
        help="Heuristic flag rate across all 25 questions.",
    )

    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Mean Answer Score", f"{summary.get('overall_mean_answer_score_pct', 'N/A')}%")
    k6.metric("Citation Score", f"{summary.get('mean_citation_score_answerable_pct', 'N/A')}%")
    k7.metric("Avg Total Latency", f"{summary.get('avg_total_time_s', 'N/A')} s")
    k8.metric("Avg Ollama RAM", f"{summary.get('avg_ollama_ram_mb', 'N/A')} MB")

    st.markdown(
        '<div class="info-card">'
        "<strong>Retrieval vs. Generation Gap:</strong> "
        f"TF-IDF retrieval locates ground-truth PDF pages in <strong>{summary.get('retrieval_hit_rate_answerable_pct', 'N/A')}%</strong> "
        f"of answerable questions (avg <code>{summary.get('avg_retrieval_time_s', 'N/A')} s</code>), "
        f"while end-to-end strict accuracy with <code>{html.escape(str(data.get('model', config.OLLAMA_MODEL)))}</code> is "
        f"<strong>{summary.get('overall_strict_accuracy_pct', 'N/A')}%</strong> "
        "(0% strict on hard multi-part table/unit questions). The small local LLM—not retrieval—is the primary accuracy bottleneck."
        "</div>",
        unsafe_allow_html=True,
    )

    # Category & metric chart
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Key Metrics (%)")
        metric_chart = {
            "Retrieval Hit Rate": float(summary.get("retrieval_hit_rate_answerable_pct") or 0),
            "OOD Rejection": float(summary.get("ood_rejection_accuracy_pct") or 0),
            "Mean Answer Score": float(summary.get("overall_mean_answer_score_pct") or 0),
            "Easy Strict Acc": float(summary.get("easy_strict_accuracy_pct") or 0),
            "Overall Strict Acc": float(summary.get("overall_strict_accuracy_pct") or 0),
            "Citation Score": float(summary.get("mean_citation_score_answerable_pct") or 0),
            "Hard Strict Acc": float(summary.get("hard_strict_accuracy_pct") or 0),
        }
        st.bar_chart(metric_chart, color="#0D9488")

    with chart_col2:
        st.subheader("Before vs. After Retrieval Comparison")
        comp_rows, comp_err = load_comparison_csv(str(COMPARISON_CSV_PATH))
        if comp_err or not comp_rows:
            st.info(comp_err or "Before/after comparison CSV unavailable.")
        else:
            b_ok = sum(1 for r in comp_rows if r.get("before_retrieval_correct") == "True")
            a_ok = sum(1 for r in comp_rows if r.get("after_retrieval_correct") == "True")
            ans_n = sum(1 for r in comp_rows if r.get("category") != "out_of_document")
            b_pct = f"{(b_ok / ans_n * 100):.1f}%" if ans_n else "N/A"
            a_pct = f"{(a_ok / ans_n * 100):.1f}%" if ans_n else "N/A"
            st.markdown(
                '<div class="info-card">'
                f"<strong>Before (original pipeline, threshold 0.06):</strong> {b_ok}/{ans_n} ({b_pct})<br>"
                f"<strong>After (header strip + section-aware + 0.07):</strong> {a_ok}/{ans_n} ({a_pct})<br>"
                "<small>Prior 25-question LLM accuracy was not measured on the old pipeline "
                "and is marked <code>NOT_MEASURED</code> in the CSV.</small>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.dataframe(
                [
                    {
                        "ID": r.get("id"),
                        "Cat": r.get("category"),
                        "Before Score": r.get("before_top_score"),
                        "Before Hit": r.get("before_retrieval_correct"),
                        "After Score": r.get("after_top_score"),
                        "After Hit": r.get("after_retrieval_correct"),
                    }
                    for r in comp_rows
                ],
                width="stretch",
                hide_index=True,
                height=240,
            )

    # Filterable per-question results
    st.subheader("Per-Question Breakdown")
    f1, f2 = st.columns([1, 1])
    with f1:
        cat_filter = st.selectbox(
            "Category",
            ["All", "easy", "hard", "out_of_document"],
            key="eval_cat_filter",
        )
    with f2:
        outcome_filter = st.selectbox(
            "Outcome",
            ["All", "Passed (Strict)", "Failed / Partial", "Hallucination Flagged"],
            key="eval_outcome_filter",
        )

    filtered = results
    if cat_filter != "All":
        filtered = [r for r in filtered if r.get("category") == cat_filter]
    if outcome_filter == "Passed (Strict)":
        filtered = [r for r in filtered if r.get("is_correct")]
    elif outcome_filter == "Failed / Partial":
        filtered = [r for r in filtered if not r.get("is_correct")]
    elif outcome_filter == "Hallucination Flagged":
        filtered = [r for r in filtered if r.get("hallucination_flag")]

    st.dataframe(
        [
            {
                "ID": r.get("id"),
                "Category": r.get("category"),
                "Answer Score": r.get("answer_score"),
                "Retrieval": "N/A" if r.get("retrieval_correct") is None else ("Hit" if r.get("retrieval_correct") else "Miss"),
                "Citation": r.get("citation_score"),
                "Abstention OK": "Yes" if r.get("abstention_correct") else "No",
                "Hallucination": "Yes" if r.get("hallucination_flag") else "No",
                "Total (s)": r.get("total_time_s"),
                "Ollama (MB)": r.get("ollama_ram_mb"),
                "Question": r.get("question"),
            }
            for r in filtered
        ],
        width="stretch",
        hide_index=True,
    )

    if filtered:
        st.markdown("**Inspect Individual Question Record**")
        selected_id = st.selectbox(
            "Select Question ID",
            [r.get("id") for r in filtered],
            key="eval_inspect_id",
        )
        rec = next((r for r in filtered if r.get("id") == selected_id), None)
        if rec:
            with st.expander(f"{rec.get('id')} — {rec.get('question')}", expanded=True):
                st.markdown(f"**Expected Answer:** {rec.get('expected_answer')}")
                st.markdown(f"**Actual Answer:** {rec.get('actual_answer')}")
                st.caption(
                    f"Expected PDF pages: {rec.get('expected_pages')} • "
                    f"Retrieved pages: {rec.get('retrieved_pages')} • "
                    f"Cited pages: {rec.get('cited_pages')} • "
                    f"Citation note: {rec.get('citation_reason')}"
                )
                if rec.get("missing_facts"):
                    st.caption(f"Missing required fact group(s): {rec.get('missing_facts')}")
                if rec.get("hallucination_reasons"):
                    st.caption(f"Hallucination flag reason(s): {rec.get('hallucination_reasons')}")


# ---------------------------------------------------------------------------
# View 4: University Index (Real Part C 25-University Database)
# ---------------------------------------------------------------------------
def render_university_index_view() -> None:
    """Display searchable, filterable database of 25 UGC State Private Universities."""
    render_page_header(
        "University Index • Part C Market Research",
        "Indian State Private Universities Readiness Index",
        "25 UGC-recognised State Private Universities scored out of 100 using publicly sourced institutional data.",
    )

    data, err = load_university_data(str(UNIVERSITY_JSON_PATH))
    if err or data is None:
        st.warning(err or "University research dataset is unavailable.")
        return

    universities: list[dict[str, Any]] = data.get("universities", [])
    if not universities:
        st.info("No university records found in dataset.")
        return

    top_score = universities[0].get("total_score", "N/A")
    avg_score = round(sum(u.get("total_score", 0) for u in universities) / len(universities), 1)
    states = sorted({u.get("state", "Unknown") for u in universities})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Universities Ranked", str(len(universities)))
    m2.metric("States Covered", str(len(states)))
    m3.metric("Top Score", f"{top_score}/100")
    m4.metric("Average Score", f"{avg_score}/100")

    st.caption(
        f"Data accessed: `{data.get('access_date', 'N/A')}` • Classification policy: "
        "UGC Section 2(f) State Private Universities only (no Deemed/Central/Public universities mixed in)."
    )

    # Top 5 spotlight strip
    st.subheader("Top 5 Priority Campuses")
    spot_cols = st.columns(5)
    for col, uni in zip(spot_cols, universities[:5]):
        with col:
            st.markdown(
                f'<div class="spotlight-card">'
                f'<p class="spotlight-rank">Rank #{uni.get("rank")}</p>'
                f'<p class="spotlight-name">{html.escape(uni.get("name", ""))}</p>'
                f'<p class="spotlight-meta">{html.escape(uni.get("state", ""))}</p>'
                f'<p class="spotlight-score">{uni.get("total_score")}/100</p>'
                f"</div>",
                unsafe_allow_html=True,
            )

    # Interactive search & filters
    st.subheader("Explore All 25 Universities")
    fc1, fc2, fc3 = st.columns([2, 1, 1])
    with fc1:
        search_u = st.text_input(
            "Search by name, city, or AI programme",
            placeholder="e.g., Amity, Hyderabad, DGX, Data Science",
            key="uni_search",
        ).strip()
    with fc2:
        state_filter = st.selectbox("State", ["All States"] + states, key="uni_state_filter")
    with fc3:
        min_score = st.slider("Min Total Score", min_value=50, max_value=95, value=50, key="uni_min_score")

    filtered_u = universities
    if state_filter != "All States":
        filtered_u = [u for u in filtered_u if u.get("state") == state_filter]
    filtered_u = [u for u in filtered_u if u.get("total_score", 0) >= min_score]
    if search_u:
        q = search_u.lower()
        filtered_u = [
            u for u in filtered_u
            if q in u.get("name", "").lower()
            or q in u.get("city", "").lower()
            or q in u.get("state", "").lower()
            or q in u.get("ai_ds_programmes", "").lower()
            or q in u.get("digital_infra_evidence", "").lower()
        ]

    st.caption(f"Showing {len(filtered_u)} of {len(universities)} universities.")
    st.dataframe(
        [
            {
                "Rank": u.get("rank"),
                "University": u.get("name"),
                "City": u.get("city"),
                "State": u.get("state"),
                "Total /100": u.get("total_score"),
                "AI/DS (20)": u.get("scores", {}).get("ai_ds_programmes"),
                "Infra (20)": u.get("scores", {}).get("digital_infra_computing"),
                "Research (15)": u.get("scores", {}).get("research_innovation_ai"),
                "Industry (15)": u.get("scores", {}).get("industry_partnerships"),
                "Placement (10)": u.get("scores", {}).get("placement_ecosystem"),
                "Smart (10)": u.get("scores", {}).get("smart_campus_digital"),
                "Scale (10)": u.get("scores", {}).get("scale_adoption_potential"),
            }
            for u in filtered_u
        ],
        width="stretch",
        hide_index=True,
    )

    if filtered_u:
        st.markdown("**University Profile Inspector**")
        chosen_name = st.selectbox(
            "Select University",
            [u.get("name") for u in filtered_u],
            key="uni_inspect_name",
        )
        u = next((item for item in filtered_u if item.get("name") == chosen_name), None)
        if u:
            with st.expander(f"#{u.get('rank')} {u.get('name')} — {u.get('total_score')}/100", expanded=True):
                st.markdown(f"**Location:** {u.get('city')}, {u.get('state')} (Est. {u.get('established')})")
                st.markdown(f"**Legal Classification:** {u.get('legal_classification')}")
                st.markdown(f"**Rankings / Accreditation:** {u.get('special_status')}")
                st.markdown(f"**AI / DS Programmes:** {u.get('ai_ds_programmes')}")
                st.markdown(f"**Digital Infrastructure:** {u.get('digital_infra_evidence')}")
                st.markdown(f"**Research & Industry:** {u.get('research_industry_evidence')}")
                st.markdown(f"**Placements:** {u.get('placement_evidence')}")
                st.markdown(f"**Major Strengths:** {u.get('major_strengths')}")
                st.markdown(f"**Potential Gaps:** {u.get('potential_gaps')}")
                st.caption(f"Unavailable public data: {u.get('unavailable_data')}")
                st.caption(f"Fact vs. Estimate: {u.get('fact_vs_estimate')}")
                sources = u.get("sources", [])
                if sources:
                    st.markdown("**Public Sources:** " + " · ".join(f"[{s}]({s})" for s in sources))


# ---------------------------------------------------------------------------
# View 5: System & Privacy (Live Runtime Diagnostics & Config Audit)
# ---------------------------------------------------------------------------
def render_system_privacy_view(
    index: dict[str, Any] | None,
    index_error: str | None,
    ollama_status: dict[str, Any],
) -> None:
    """Display local runtime status, memory telemetry, config snapshot, and privacy guarantees."""
    render_page_header(
        "System & Privacy • Local Diagnostics",
        "Runtime Health & Privacy Controls",
        "Verify local Ollama connectivity, memory consumption, active configuration, and zero-cloud guarantees.",
    )

    py_ram = get_process_ram_mb()
    ollama_ram = get_ollama_runner_ram_mb()
    vm = psutil.virtual_memory()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("App Python RAM", f"{py_ram:.1f} MB")
    c2.metric(
        "Ollama + Runner RAM",
        f"{ollama_ram:.1f} MB" if ollama_ram is not None else "N/A",
        help="Sum of visible local ollama and llama-server processes.",
    )
    c3.metric("System RAM Used", f"{vm.percent:.1f}%")
    c4.metric("System RAM Free", f"{vm.available / (1024 ** 3):.2f} GB")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Local Runtime Status")
        if ollama_status.get("running") and ollama_status.get("model_available"):
            st.success(f"Ollama online at {config.OLLAMA_BASE_URL} • Model '{config.OLLAMA_MODEL}' ready.")
        elif ollama_status.get("running"):
            st.warning(ollama_status.get("error") or "Ollama running, model unavailable.")
        else:
            st.error(ollama_status.get("error") or "Ollama is unreachable.")

        if index is not None:
            meta = index.get("metadata", {})
            st.success(
                f"TF-IDF index cached: {meta.get('source_file', 'Unknown')} "
                f"({meta.get('total_chunks', len(index.get('chunks', [])))} chunks)"
            )
        else:
            st.error(index_error or "TF-IDF index is not loaded.")

        if st.button("Re-check Local Runtime", key="sys_recheck_btn", type="primary"):
            st.session_state["ollama_status"] = check_ollama_status()
            st.rerun()

    with col_right:
        st.subheader("Privacy & Local-Only Guarantee")
        checks = [
            ("PDF Extraction", "Local PyMuPDF"),
            ("Vector Retrieval", "Local scikit-learn TF-IDF"),
            ("LLM Inference", "http://localhost:11434"),
            ("Cloud LLM APIs", "None configured"),
            ("External Embeddings", "None configured"),
            ("Index Persistence", "Local disk (data/index/)"),
        ]
        rows_html = "".join(
            f'<div class="privacy-row">'
            f"<span><strong>{html.escape(label)}</strong></span>"
            f'<span class="status-badge badge-teal" style="margin:0;">{html.escape(val)}</span>'
            f"</div>"
            for label, val in checks
        )
        st.markdown(f'<div class="info-card">{rows_html}</div>', unsafe_allow_html=True)

    st.subheader("Active Configuration Snapshot (config.py)")
    cfg_rows = [
        {"Setting": "OLLAMA_MODEL", "Value": str(config.OLLAMA_MODEL)},
        {"Setting": "OLLAMA_GENERATE_URL", "Value": str(config.OLLAMA_GENERATE_URL)},
        {"Setting": "OLLAMA_TIMEOUT_SECONDS", "Value": str(config.OLLAMA_TIMEOUT_SECONDS)},
        {"Setting": "OLLAMA_KEEP_ALIVE", "Value": str(config.OLLAMA_KEEP_ALIVE)},
        {"Setting": "CHUNK_SIZE / CHUNK_OVERLAP", "Value": f"{config.CHUNK_SIZE} / {config.CHUNK_OVERLAP} words"},
        {"Setting": "MAX_TFIDF_FEATURES", "Value": str(config.MAX_TFIDF_FEATURES)},
        {"Setting": "TOP_K", "Value": str(config.TOP_K)},
        {"Setting": "SIMILARITY_THRESHOLD", "Value": str(config.SIMILARITY_THRESHOLD)},
        {"Setting": "MIN_RELATIVE_SCORE_RATIO", "Value": str(config.MIN_RELATIVE_SCORE_RATIO)},
        {"Setting": "MAX_CONTEXT_CHARS", "Value": str(config.MAX_CONTEXT_CHARS)},
        {"Setting": "temperature / top_p", "Value": f"{config.OLLAMA_OPTIONS.get('temperature')} / {config.OLLAMA_OPTIONS.get('top_p')}"},
        {"Setting": "num_ctx / num_predict", "Value": f"{config.OLLAMA_OPTIONS.get('num_ctx')} / {config.OLLAMA_OPTIONS.get('num_predict')}"},
    ]
    st.dataframe(cfg_rows, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title=config.APP_TITLE,
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    # Initialize persistent session state (chat history survives section switches).
    if "active_section" not in st.session_state:
        st.session_state["active_section"] = "Assistant"
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "pending_question" not in st.session_state:
        st.session_state["pending_question"] = None
    if "ollama_status" not in st.session_state:
        st.session_state["ollama_status"] = check_ollama_status()

    # Load and cache the pre-built TF-IDF index once.
    index: dict[str, Any] | None = None
    index_error: str | None = None
    try:
        index = get_cached_index(str(config.INDEX_DIR))
    except FileNotFoundError as exc:
        index_error = (
            f"{exc}\n\nBuild the index first with:\n"
            "`python ingest.py --pdf data/curriculum.pdf`"
        )
    except Exception as exc:
        index_error = f"Failed to load retrieval index: {exc}"

    render_sidebar(index, index_error, st.session_state["ollama_status"])

    section = st.session_state["active_section"]
    if section == "Assistant":
        render_assistant_view(index, index_error)
    elif section == "Document Library":
        render_document_library_view(index, index_error)
    elif section == "Evaluation Insights":
        render_evaluation_view()
    elif section == "University Index":
        render_university_index_view()
    elif section == "System & Privacy":
        render_system_privacy_view(index, index_error, st.session_state["ollama_status"])
    else:
        st.session_state["active_section"] = "Assistant"
        render_assistant_view(index, index_error)


if __name__ == "__main__":
    main()
