# One-Page Submission Note — CAMPUSIQ (OnDevice AI Assistant)

## Tools & Technologies Used

- **Language & Runtime:** Python `3.13.5` on Windows (8 GB RAM, Intel integrated graphics, CPU-only)
- **Local LLM & Serving:** Ollama (`0.40.26`) running **`qwen2.5:1.5b`** locally via `http://localhost:11434/api/generate` (`llama-server.exe`)
- **PDF Processing & Retrieval:** PyMuPDF (`pymupdf`), `scikit-learn` (`TfidfVectorizer` + `cosine_similarity`), `joblib`, `numpy`
- **Application & Telemetry:** Streamlit, `requests`, `psutil`
- **Evaluation & Documentation:** Custom resumable Python harness (`evaluation.py`), JSON/CSV/Markdown exports, Git, Mermaid diagrams

## What I Learned

1. **Retrieval bugs hide inside PDF boilerplate:** Running headers repeating `"Minimum Credits to be earned: 165"` on 343 of 350 pages collapsed TF-IDF IDF weights and caused queries to retrieve password-policy pages instead of the credit summary. Dynamically stripping repeating headers and making chunks section-aware raised answerable retrieval hit rate from **90.0%** (`18/20`) to **95.0%** (`19/20`).
2. **Simpler retrieval can beat heavier features:** Benchmarking Word-only vs. Hybrid Word+Char TF-IDF across 17 queries showed character n-grams added substring noise on short unrelated queries (`0.0000` → `0.0435` on `"chocolate cake"`). Measuring beat assuming.
3. **Retrieval ≠ End-to-End Accuracy:** Even with **95.0%** retrieval hit rate in `6.3 ms`, strict end-to-end accuracy with `qwen2.5:1.5b` was **32.0%** (mean answer score **46.0%**, OOD rejection **80.0%**, heuristic hallucination rate **28.0%**). Small models struggle with flattened multi-column tables and literally copy example page numbers from prompt instructions (`[Page 8]`, `[Page 19]`).
4. **Honest measurement matters on constrained hardware:** On Windows, Ollama 0.40+ runs the model inside `llama-server.exe` (~1.2–1.95 GB RSS) separately from `ollama.exe` (~42 MB). Measuring only `ollama.exe` would have dramatically understated RAM usage.
5. **Data hygiene prevents silent errors:** Keeping Indian university legal classifications strictly separated (all 25 State Private Universities, distinguishing Manipal University Jaipur from MAHE Deemed and SRM University-AP from SRMIST Deemed) prevents misleading comparisons.

## What I Would Build in Week One (If Selected)

1. **Fix Prompt Citation Leakage & Enforce Exact-Page Attribution:** Replace literal `[Page 8]` / `[Page 19]` formatting examples with `[Page N]`, and store per-sentence/per-paragraph page tags inside chunks so citations never drift to the chunk start page.
2. **Table-Aware PDF Extraction:** Use PyMuPDF table detection (`page.find_tables()`) to serialize curriculum and credit-distribution tables as structured Markdown tables instead of flattened space-separated strings—directly targeting failures like `H02`, `H05`, `H08`, and `H10`.
3. **Deterministic Pre-Answer Verification & Model A/B Benchmark:** Re-run the exact same 25-question suite against `qwen2.5:3b` (where RAM allows) and evaluate a lightweight cross-encoder or hybrid BM25 retriever to measure exact accuracy-vs-latency trade-offs.
4. **Real Browser E2E Checks & Multi-PDF Upload Workflow:** Add safe PDF upload/indexing directly in the Streamlit sidebar with live progress and automated UI smoke checks.
