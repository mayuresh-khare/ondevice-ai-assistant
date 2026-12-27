# CAMPUSIQ — OnDevice AI Assistant

**Private Academic Intelligence, Running Locally.**

A fully local, privacy-first, document-based question-answering assistant built with **Streamlit**, **PyMuPDF**, **scikit-learn TF-IDF**, and **Ollama (`qwen2.5:1.5b`)**—engineered to run on a standard **Windows 8 GB RAM laptop with Intel integrated graphics** and **zero cloud APIs**.

---

## 1. Problem Statement & Introduction

Students and academic staff frequently need fast answers from large institutional PDFs (regulations, curricula, syllabi, handbooks). Uploading private or internal university documents to cloud LLM APIs raises data-privacy, recurring-cost, and internet-dependency concerns.

**CAMPUSIQ (OnDevice AI Assistant)** solves this by implementing an entirely local Retrieval-Augmented Generation (RAG) pipeline. The project is organized into three internship assignment parts:

- **Part A — Local RAG Application:** PDF ingestion, TF-IDF retrieval, local Ollama Q&A, source transparency, abstention, and live latency/RAM monitoring.
- **Part B — Systematic Evaluation:** 25 PDF-verified test questions (10 easy, 10 hard, 5 out-of-document), resumable automated scoring, hallucination heuristics, and baseline-vs-improved comparison.
- **Part C — University Market Research:** Source-backed, scored database of 25 UGC-recognised Indian State Private Universities evaluated for AI-enabled campus readiness.

Demo document evaluated in this repository's benchmarks: **B.Tech. Artificial Intelligence and Data Science Curriculum (350 PDF pages, Bannari Amman Institute of Technology, Regulations 2022)**.

> **Note on PDF redistribution:** `data/curriculum.pdf` and the generated `data/index/` files are **excluded from Git** via `.gitignore` unless redistribution permission is confirmed. Clone users provide their own PDF locally and build the index with `ingest.py` (see Section 8).

---

## 2. What CAMPUSIQ Does

1. Extracts text page-by-page from a PDF using **PyMuPDF** while preserving original **1-based PDF page numbers**.
2. Dynamically strips boilerplate running headers repeating across ≥20% of pages (343/350 pages in `curriculum.pdf`) so TF-IDF weights are not distorted.
3. Splits pages into **section-aware, 500-word chunks with 80-word overlap**, keeping course headings attached to syllabus units without bleeding across courses.
4. Indexes chunks locally using **scikit-learn Word TF-IDF** (`float32` sparse matrix, `~2.35 MB` on disk).
5. Retrieves top-3 candidate passages using **cosine similarity**, applies a **two-layer abstention pipeline** (similarity threshold `0.07` + relative-score filter `0.70` + strict LLM grounding prompt), and generates answers locally with **`qwen2.5:1.5b` via Ollama**.
6. Displays **live performance metrics** (retrieval time, generation time, total time, Python process RAM) and **expandable raw supporting passages** with page numbers and similarity scores.

---

## 3. Key Features

- **100% Local & Offline Inference:** No paid APIs, cloud LLMs, external embedding services, or vector databases.
- **Memory-Efficient Retrieval:** Lightweight Word TF-IDF + cosine similarity (`~6.3 ms` average retrieval, `~2.35 MB` saved index).
- **Dynamic Header Stripping & Section-Aware Chunking:** Fixes IDF distortion from repeated headers and links `UNIT I–V` syllabi to their course codes/titles.
- **Two-Layer Abstention:** Layer 1 skips Ollama on clearly off-topic queries (`top_score < 0.07`); Layer 2 instructs the LLM to abstain when passages do not support the question.
- **Source Transparency & Citation Verification:** Every answer includes expandable supporting passages and checks inline `[Page X]` citations against actual retrieved pages.
- **Streamlit Five-Section SaaS Dashboard:** Hybrid dark-navy sidebar and soft-white workspace with **Assistant**, **Document Library**, **Evaluation Insights**, **University Index**, and **System & Privacy** views, live Ollama runtime health check, Python/Ollama RAM monitors, suggested questions, session chat history preserved across navigation, and Clear Chat control.
- **Resumable 25-Question Evaluation Harness:** Saves after every question and measures both Python RAM and Ollama/`llama-server.exe` RAM separately.

---

## 4. System Architecture

```mermaid
flowchart TD
    A["PDF Document (data/curriculum.pdf)"] --> B["ingest.py: PyMuPDF Page Extraction (1-based page numbers)"]
    B --> C["Dynamic Running-Header Removal (>=20% pages)"]
    C --> D["Section-Aware Chunking (500 words, 80 overlap)"]
    D --> E["scikit-learn TfidfVectorizer (1-2 ngrams, float32)"]
    E --> F[("Local Index (data/index/)")]

    U["User Question (Streamlit UI)"] --> G["app.py: Cached Index Loader (@st.cache_resource)"]
    F --> G
    G --> H["retrieve_passages() + Cosine Similarity (TOP_K=3)"]
    H --> I{"top_score >= 0.07?"}
    I -- "No" --> J["Layer-1 Abstention (Skip Ollama)"]
    I -- "Yes" --> K["Relative-Score Filter (>= 0.70 * top_score)"]
    K --> L["build_grounded_prompt() (MAX_CONTEXT_CHARS=5000)"]
    L --> M["Local Ollama HTTP API (localhost:11434/api/generate)"]
    M --> N["qwen2.5:1.5b (CPU Inference)"]
    N --> O["Answer + Citation Verifier + Metrics (psutil / perf_counter)"]
    J --> O
    O --> P["Streamlit Chat UI + Expandable Raw Passages"]
```

---

## 5. Technology Stack & Local Model Details

| Component | Technology | Role & Rationale |
| :--- | :--- | :--- |
| **Local LLM** | **Qwen 2.5 1.5B** (`qwen2.5:1.5b`, ~986 MB) | Compact instruction-tuned small language model capable of CPU inference on 8 GB RAM laptops |
| **LLM Runtime** | **Ollama** (`http://localhost:11434/api/generate`) | Local model server running `qwen2.5:1.5b` via `llama-server.exe` on Windows; auto-unloads after `5m` idle (`keep_alive`) |
| **Retrieval** | **scikit-learn** (`TfidfVectorizer` + `cosine_similarity`) | Zero-GPU, sparse `float32` retrieval (`ngram_range=(1, 2)`, `max_features=20000`) — replaces heavyweight neural embedding models |
| **PDF Parsing** | **PyMuPDF** (`pymupdf`) | Fast, low-memory PDF extraction preserving exact 1-based page numbers |
| **Frontend** | **Streamlit** | Clean interactive dashboard with cached resources and session chat history |
| **Serialization** | **joblib** + **JSON** + **NumPy** | Fast local persistence of sparse matrices and human-readable `chunks.json` |
| **HTTP & Telemetry** | **requests** + **psutil** | Direct local Ollama calls (no heavy SDKs) and real RSS RAM measurement |

**Active generation options ([config.py](config.py)):** `temperature=0.1`, `top_p=0.9`, `num_ctx=2560`, `num_predict=256`, `repeat_penalty=1.1`, `timeout=120s`, `keep_alive="5m"`.

---

## 6. Hardware & Software Requirements

Tested target environment:
- **OS:** Windows 10 / 11
- **RAM:** 8 GB (observed footprint: **~211 MB** Python/Streamlit + **~1.2–1.95 GB** Ollama/`llama-server.exe`)
- **GPU:** Not required (tested on **Intel integrated graphics**, CPU inference)
- **Python:** `3.13.5`
- **Disk Space:** ~1.5 GB (for Ollama + `qwen2.5:1.5b` + Python dependencies)

---

## 7. Windows Installation Instructions (Fresh Clone)

```powershell
# 1. Clone the repository and enter the project folder
git clone https://github.com/mayuresh-khare/ondevice-ai-assistant.git
cd ondevice-ai-assistant

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install lightweight Python dependencies
pip install -r requirements.txt
```

### Installing Ollama & Downloading `qwen2.5:1.5b`

1. Download and install Ollama for Windows from https://ollama.com/download (or install via winget: `winget install Ollama.Ollama`).
2. Restart your PowerShell window, then verify Ollama and download the local model (~986 MB):
   ```powershell
   ollama --version
   ollama pull qwen2.5:1.5b
   ollama list
   ```
   *(If `ollama` is not on your shell `PATH`, invoke it using `& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"`.)*

---

## 8. Providing a PDF, Indexing & Running the Application

Because `data/curriculum.pdf` is not bundled in Git, supply your own text-based PDF before running the app:

1. **Place your PDF inside `data/`** (for example, `data/curriculum.pdf` or `data/your_document.pdf`).

2. **Build the local TF-IDF index:**
   ```powershell
   # Option A: if your PDF is named data/curriculum.pdf
   python ingest.py --pdf data/curriculum.pdf

   # Option B: any other PDF filename
   python ingest.py --pdf data/your_document.pdf --index-dir data/index
   ```
   *(This creates `data/index/` locally with `chunks.json`, `index_meta.json`, `tfidf_matrix.joblib`, and `tfidf_vectorizer.joblib`.)*

3. **Ensure Ollama is running locally:**
   ```powershell
   & "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" serve
   ```
   *(Skip if the Ollama desktop app is already running in the system tray.)*

4. **Launch the Streamlit interface:**
   ```powershell
   streamlit run app.py
   ```
   Open the local URL printed by Streamlit (typically `http://localhost:8501`).

> **Note:** On a fresh clone, the **Evaluation Insights** and **University Index** tabs work immediately using the saved JSON/CSV deliverables. The **Assistant** and **Document Library** tabs require generating `data/index/` from your local PDF first.

---

## 9. Adding and Indexing Another PDF

`ingest.py` accepts custom paths and parameters via CLI flags:

```powershell
# Replace the default index with another PDF
python ingest.py --pdf data/your_document.pdf --index-dir data/index

# Build and immediately test retrieval
python ingest.py --pdf data/your_document.pdf --query "your search question" --top-k 3

# Query an already-built index without re-ingesting
python ingest.py --query-only --query "minimum credits to be earned" --top-k 3

# Optional chunking overrides
python ingest.py --pdf data/your_document.pdf --chunk-size 500 --overlap 80
```

Restart or refresh the Streamlit app after rebuilding `data/index/` so `@st.cache_resource` loads the new index.

---

## 10. Running the 25-Question Evaluation (Part B)

```powershell
# Run or automatically resume from saved progress in evaluation/evaluation_results.json
python evaluation.py

# Run a completely fresh 25-question evaluation (overwrites prior saved progress)
python evaluation.py --fresh

# Evaluate only N uncompleted questions in one session (saves after every question)
python evaluation.py --limit 5
```

Generated artifacts:
- `evaluation/test_questions.json` — 25 PDF-verified questions (10 easy, 10 hard, 5 out-of-document)
- `evaluation/evaluation_results.json` — full per-question answers, citations, timings, RAM, and config snapshot
- `evaluation/before_after_comparison.csv` — baseline vs. improved retrieval comparison across all 25 questions
- `evaluation/evaluation_report.md` — GitHub-ready evaluation report with worst failures

### Evaluation Metric Definitions

- **Answer Correctness (`0.0`, `0.5`, `1.0`):** Checks required PDF-verified fact groups. `1.0` = all groups matched (no abstention); `0.5` = ≥50% and <100% matched (partial credit, never rounded to `1.0`); `0.0` = <50%, false abstention, or runtime error. Out-of-document questions score `1.0` iff correctly abstained.
- **Overall Strict Accuracy:** Percentage of all 25 questions with `answer_score == 1.0` (or `abstention_correct == True` for OOD) **and** `hallucination_flag == False`.
- **Retrieval Hit Rate:** Percentage of the 20 answerable questions where at least one retrieved passage contains a ground-truth PDF page.
- **Citation Score (`0.0`, `0.5`, `1.0`):** Strictly inspects `[Page X]` tags written *inside the generated answer*. `1.0` = exact ground-truth page cited with zero fabricated pages; `0.5` = valid chunk-offset page cited; `0.0` = missing, wrong, or fabricated.
- **Hallucination Rate (Heuristic):** Flags answering an OOD question, fabricated `[Page X]` citations outside retrieved chunks, non-abstained answerable responses with zero matched required facts, or numbers ≥10 absent from retrieved context.

---

## 11. Actual Measured Benchmark Results

All metrics below are **real measurements** from [evaluation/evaluation_report.md](evaluation/evaluation_report.md) (`25 / 25` questions, `qwen2.5:1.5b` local CPU, `2026-12-27`). **This assistant does not achieve high end-to-end strict accuracy yet—reporting the gap honestly is central to the evaluation:**

| Metric | Measured Result |
| :--- | :--- |
| **Overall Strict Accuracy** | **32.0%** |
| **Overall Mean Answer Score (with `0.5` partial credit)** | **46.0%** (`7` partial-credit answers) |
| **Easy-Question Strict Accuracy (`E01`–`E10`)** | **40.0%** (mean score: `55.0%`) |
| **Hard-Question Strict Accuracy (`H01`–`H10`)** | **0.0%** (mean score: `20.0%`) |
| **Out-of-Document Rejection Accuracy (`O01`–`O05`)** | **80.0%** (`4/5`; `O04` failed) |
| **Retrieval Hit Rate (20 answerable)** | **95.0%** (`19/20`, up from **90.0%** / `18/20` baseline) |
| **Mean Citation Score (20 answerable)** | **20.0%** |
| **Hallucination Rate (Heuristic)** | **28.0%** (`7/25`) |
| **Average Retrieval Time** | **0.0063 s** (`6.3 ms`) |
| **Average Generation Time** | **36.82 s** |
| **Average Total Response Time** | **36.83 s** |
| **Average Python Process RAM** | **211.31 MB** (peak: `211.43 MB`) |
| **Average Ollama + `llama-server.exe` RAM** | **1627.83 MB** (peak: `1950.46 MB`) |

### Explaining the Retrieval-vs-Generation Gap (`95%` vs `32%`)

The benchmark clearly separates **retrieval quality** from **small-model generation quality**:
- **Retrieval succeeds (`95.0%` hit rate in `6.3 ms`):** Dynamic running-header removal and section-aware chunking successfully surface the right PDF pages for 19 of 20 answerable questions (missing only `H10`, VII Semester table on Page 11).
- **Generation is the primary bottleneck (`32.0%` strict accuracy):** `qwen2.5:1.5b` struggles to accurately read flattened multi-column credit tables (`H02`, `H05`, `H08`), occasionally mislabels unit numbers (`H03`, `H07`), drops or copies literal formatting-example page numbers (`[Page 8]` / `[Page 19]`), and once fabricated an exam schedule (`O04`).

---

## 12. University Research Methodology (Part C)

Part C evaluates **25 UGC-recognised Indian State Private Universities** (Section 2(f)) for AI-enabled campus readiness, explicitly excluding Deemed-to-be, Central, and Public/State universities to prevent silent classification mixing.

Weighted `100`-point rubric ([university_research/scoring_methodology.md](university_research/scoring_methodology.md)):
1. AI, ML & Data Science academic programmes (`20`)
2. Digital infrastructure & computing facilities (`20`)
3. Research, innovation & AI initiatives (`15`)
4. Industry collaborations & technology partnerships (`15`)
5. Placement ecosystem & employability (`10`)
6. Smart campus & digital transformation (`10`)
7. Institutional scale & adoption potential (`10`)

Top 5 ranked State Private Universities: **Amity University, Noida (`92`)**, **Chandigarh University (`90`)**, **Lovely Professional University (`87`)**, **Bennett University (`85`)**, and **Mahindra University (`85`)**. Full deliverables live in `university_research/`.

---

## 13. Privacy Model

- **Zero external data transfer:** PDF extraction, chunking, TF-IDF vectorization, cosine similarity search, prompt assembly, and `qwen2.5:1.5b` inference all execute locally on the user's machine.
- **No cloud keys or telemetry APIs:** All model traffic goes strictly to `http://localhost:11434`.
- **Auditability:** Raw extracted chunks reside in human-readable `data/index/chunks.json`.

---

## 14. Known Limitations & Future Improvements

1. **Small-model (`1.5B`) reasoning limits:** Flattened PDF tables and multi-course disambiguation (`H01`, `H02`, `H05`, `H08`) require table-aware parsing or a stronger local model (e.g., `qwen2.5:3b` or `7b` on 16+ GB RAM).
2. **Prompt example leakage:** Literal page numbers in prompt formatting examples (`[Page 8]`, `[Page 19]`) were occasionally copied by `qwen2.5:1.5b` (`H04`, `H05`, `H07`). Replacing them with `[Page N]` will reduce spurious citations.
3. **Chunk-start page offset:** Multi-page chunks sometimes lead the model to cite the first page of the chunk rather than the exact interior page.
4. **CPU latency:** Average generation time is **~36.8 s** on Intel integrated graphics CPU inference.
5. **Single-modal extraction:** Image-only/scanned PDFs require OCR (not included to keep dependencies lightweight).
6. **Public-data gaps in Part C:** Exact GPU node counts, AI-branch-only audited median CTCs, and NAAC grades for newer universities (2019–2021) are flagged as unavailable rather than estimated.

---

## 15. Screenshots

### 1. Assistant
![Assistant Landing View](screenshots/01-assistant.png)

### 2. Document Library
![Document Library View](screenshots/02-document-library.png)

### 3. Evaluation Insights
![Evaluation Insights View](screenshots/03-evaluation.png)

### 4. University Index
![University Index View](screenshots/04-university-index.png)

### 5. System & Privacy
![System and Privacy View](screenshots/05-system-privacy.png)

---

## 16. Project Directory Structure

```text
OnDevice-AI-Assistant/
├── .streamlit/
│   └── config.toml                     # Native light base theme & teal accent tokens
├── .gitignore                          # Excludes .venv, caches, PDFs, index binaries & secrets
├── LICENSE                             # MIT License
├── app.py                              # 5-section Streamlit dashboard, Ollama integration & metrics
├── config.py                           # Centralized paths, Ollama options, thresholds & prompts
├── ingest.py                           # PyMuPDF extraction, header removal, chunking, TF-IDF index
├── evaluation.py                       # Resumable 25-question evaluator & baseline comparison
├── requirements.txt                    # Lightweight Python 3.13.5 dependencies
├── README.md                           # Project documentation (this file)
├── data/
│   ├── .gitkeep                        # Preserves empty data/ directory in Git
│   ├── curriculum.pdf                  # User-supplied PDF (gitignored — not bundled)
│   └── index/                          # Regenerable local TF-IDF index (gitignored)
├── evaluation/
│   ├── test_questions.json             # 25 PDF-verified ground-truth test questions
│   ├── evaluation_results.json         # Full machine-readable evaluation output
│   ├── evaluation_report.md            # GitHub-ready evaluation report
│   └── before_after_comparison.csv     # Baseline vs. improved retrieval & timing comparison
├── university_research/
│   ├── university_scoring.csv          # Excel-ready scored database of 25 universities
│   ├── university_research.json        # Machine-readable university dataset
│   ├── university_research_report.md   # Full ranked report & Top 5 deep-dive
│   ├── scoring_methodology.md          # 100-point rubric & classification policy
│   └── sources.md                      # Official public URLs & access date
├── submission/
│   └── one_page_note.md                # One-page internship submission reflection note
└── screenshots/                        # Captured UI screenshots
    ├── 01-assistant.png                # Assistant landing view
    ├── 02-document-library.png         # Document Library & chunk browser
    ├── 03-evaluation.png               # Evaluation Insights dashboard
    ├── 04-university-index.png         # University Index & Top 5 spotlight
    └── 05-system-privacy.png           # System & Privacy diagnostics
```
