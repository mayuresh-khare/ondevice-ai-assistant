# Systematic Evaluation Report — OnDevice AI Assistant

- **Generated (UTC):** `2026-12-27 15:08:42`
- **Document:** `curriculum.pdf` (B.Tech AI & DS Curriculum, 350 PDF pages)
- **Model:** `qwen2.5:1.5b` via local Ollama (`http://localhost:11434`)
- **Retrieval Settings:** `TOP_K=3`, `SIMILARITY_THRESHOLD=0.07`, `MIN_RELATIVE_SCORE_RATIO=0.7`, `MAX_CONTEXT_CHARS=5000`
- **Cloud APIs Used:** None (100% local execution)

---

## 1. Summary Metrics

| Metric | Value |
| :--- | :--- |
| Total Questions | 25 (10 easy, 10 hard, 5 out-of-document) |
| Overall Strict Accuracy | 32.0% |
| Overall Mean Answer Score (with 0.5 partial credit) | 46.0% |
| Easy-Question Strict Accuracy | 40.0% (mean score: 55.0%) |
| Hard-Question Strict Accuracy | 0.0% (mean score: 20.0%) |
| Out-of-Document Rejection Accuracy | 80.0% |
| Retrieval Hit Rate (Answerable) | 95.0% |
| Mean Citation Score (Answerable) | 20.0% |
| Hallucination Rate (Heuristic) | 28.0% (7/25) |
| Partial Credit Answers (`0.5`) | 7 |
| Average Retrieval Time | 0.0063 s |
| Average Generation Time | 36.8181 s |
| Average Total Response Time | 36.8252 s |
| Average Python Process RAM | 211.3108 MB (peak: 211.43 MB) |
| Average Ollama Process RAM | 1627.8308 MB (peak: 1950.46 MB) |

---

## 2. How Each Metric Is Calculated

- **Answer Correctness Score (`0.0`, `0.5`, `1.0`):** Each answerable question defines required fact groups (verified directly against `curriculum.pdf`). Matching **100%** of groups without abstaining scores `1.0`; matching **≥50% and <100%** scores `0.5` (partial credit — never rounded to full marks); otherwise `0.0`. Out-of-document questions score `1.0` iff correctly abstained.
- **Overall Strict Accuracy:** Percentage of all 25 questions with `is_correct = True` (`answer_score == 1.0` and `hallucination_flag == False` for answerable; `abstention_correct == True` and `hallucination_flag == False` for out-of-document).
- **Retrieval Correctness:** For answerable questions, `True` if at least one retrieved passage contains at least one ground-truth PDF page number.
- **Citation Correctness (`0.0`, `0.5`, `1.0`):** Requires explicit `[Page X]` citations *inside the generated answer*. `1.0` if an exact ground-truth page is cited with zero fabricated pages; `0.5` if a retrieved chunk offset page (e.g., chunk `[243, 244]` cited as `[Page 243]`) is cited; `0.0` if missing, wrong, or fabricated. Never awards credit simply because a page appeared in retrieved passages.
- **Correct Abstention Detection:** Checks `abstained_threshold`, `abstained_model`, exact `NOT_FOUND_MESSAGE`, or explicit natural-language abstention phrases (e.g., `'not specified in the given PDF excerpts'`).
- **Hallucination Detection (Heuristic):** Flags (a) answering an out-of-document question, (b) fabricated `[Page X]` citations not in retrieved passages, (c) non-abstained answerable responses with zero matched required facts (distinguishing wrong answers from incomplete ones), or (d) numeric values `>= 10` absent from retrieved passage text and page numbers.
- **Memory Measurement:** `Python RAM` uses `psutil.Process(pid).memory_info().rss`. `Ollama RAM` sums RSS across visible local `ollama` and `llama-server` processes (Ollama 0.40+ runs the loaded model inside `llama-server.exe` on Windows).

---

## 3. Before vs. After Pipeline Comparison

> **Honesty Note:** Retrieval metrics below are **newly measured on all 25 questions** for both the original baseline pipeline (in-memory) and the improved pipeline. Full 25-question historical **LLM accuracy** was **not** previously run on the old pipeline, so unmeasured prior LLM cells are explicitly labeled `NOT_MEASURED` in `before_after_comparison.csv`.

| Dimension | Before (Original Pipeline) | After (Improved Pipeline) |
| :--- | :--- | :--- |
| Running-header removal | Disabled (343/350 repeating headers kept) | Enabled (dynamic strip, 343/350 pages) |
| Chunking | 500w / 80w overlap, cross-course | 500w / 80w overlap, section-aware |
| Similarity threshold | `0.06` | `0.07` |
| Relative-score filter | None | `0.70` × `top_score` |
| Retrieval Hit Rate (20 answerable) | **90.0%** (18/20) | **95.0%** (19/20) |
| OOD Threshold-Only Rejections (5 OOD) | 2/5 | 1/5 |
| Historical 25-Q LLM Accuracy | `NOT_MEASURED` (only 3 ad-hoc checks recorded) | 32.0% (strict, measured here) |

---

## 4. Three Worst Failures (From Actual Test Results)

### Failure 1: `H10` (hard)
- **Question:** Which named core courses and project work are listed in VII Semester, and what is the total number of credits for VII Semester?
- **Expected Answer:** VII Semester lists 22AI701 Data Visualization (4 credits), 22AI702 AI for Robotics (3 credits), Professional Electives VI to IX (3 credits each), and 22AI707 Project Work I (2 credits), for a total of 21 credits.
- **Actual Answer:** The VII Semester includes the Employability Enhancement Course (EEC) and Professional Core (PC). The total number of credits for VII Semester is 165. [Page 19]
- **Scores:** `answer_score=0.0`, `citation_score=0.0`, `hallucination_flag=True`
- **Why It Failed:** Expected page(s) [11] were not retrieved (got [19]). Hallucination check triggered: unsupported_wrong_answer. Citation issue (cited_wrong_page).
- **Recommended Correction:** Improve chunking/section tagging around tables or increase TOP_K for this query class.

### Failure 2: `H05` (hard)
- **Question:** How many total credits are assigned to Employability Enhancement Courses (EEC) and what percentage of total credits does that represent?
- **Expected Answer:** Employability Enhancement Courses (EEC) are assigned 18 total credits, representing 10.09% of total credits.
- **Actual Answer:** Employability Enhancement Courses (EEC) are assigned a total of 2 credits and represent 10% of the total credits. [Page 8]
- **Scores:** `answer_score=0.0`, `citation_score=0.0`, `hallucination_flag=True`
- **Why It Failed:** Incomplete/incorrect answer (score=0.0). Missing facts: ['18', '10.09']. Hallucination check triggered: fabricated_page_citation:[8], unsupported_wrong_answer. Citation issue (fabricated_page_citation_[8]).
- **Recommended Correction:** Ensure all relevant chunks (e.g., dual courses or full tables) fit within MAX_CONTEXT_CHARS.

### Failure 3: `H07` (hard)
- **Question:** In 22AI601 Natural Language Processing, which unit covers TF-IDF and Word2vec, and what similarity measure is mentioned?
- **Expected Answer:** UNIT III (Semantic Parsing) covers TF-IDF and Word2vec, and mentions Cosine for measuring similarity.
- **Actual Answer:** In 22AI601 Natural Language Processing, UNIT IV covers TF-IDF and Word2vec, and a similarity measure mentioned is cosine for measuring similarity [Page 8].
- **Scores:** `answer_score=0.0`, `citation_score=0.0`, `hallucination_flag=True`
- **Why It Failed:** Incomplete/incorrect answer (score=0.0). Missing facts: ['unit iii / unit 3', 'semantic parsing']. Hallucination check triggered: fabricated_page_citation:[8]. Citation issue (fabricated_page_citation_[8]).
- **Recommended Correction:** Ensure all relevant chunks (e.g., dual courses or full tables) fit within MAX_CONTEXT_CHARS.

---

## 5. Per-Question Results

| ID | Cat | Ans | Ret | Cit | Abst OK | Halluc | Total (s) | Py RAM | Ollama RAM | Expected Pages | Actual Answer (preview) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `E01` | easy | 1.0 | ✅ | 0.0 | ✅ | — | 6.1777 | 210.68 | 1232.57 | 8,19 | The minimum credits to be earned are 165, as stated in Excerpt 2 on Page 7. |
| `E02` | easy | 1.0 | ✅ | 0.0 | ✅ | — | 11.0663 | 211.24 | 1255.73 | 3 | PEO1: Competent engineering professionals to use Artificial Intelligence and Data Science to solve engineering… |
| `E03` | easy | 0.5 | ✅ | 0.5 | ✅ | — | 37.0895 | 211.29 | 1283.2 | 10,116 | 22AI603 DEEP LEARNING [Page 12] |
| `E04` | easy | 1.0 | ✅ | 1.0 | ✅ | — | 32.3662 | 211.3 | 1318.67 | 121 | To understand the fundamental concepts and components used in data visualization. To learn tools and technique… |
| `E05` | easy | 0.0 | ✅ | 1.0 | ✅ | — | 39.8354 | 211.28 | 1345.84 | 110 | To apply basic mathematical models and methods in NLP applications to formulate computational solutions. [Page… |
| `E06` | easy | 0.5 | ✅ | 0.0 | ✅ | — | 73.0674 | 211.28 | 1383.07 | 11 | 22AI801 Project Work II [Page 130] |
| `E07` | easy | 0.0 | ✅ | 0.0 | ❌ | — | 38.3445 | 211.29 | 1451.24 | 10,96 | I cannot find the answer to this question in the provided document. |
| `E08` | easy | 0.0 | ✅ | 0.0 | ❌ | — | 25.1181 | 211.29 | 1486.67 | 97 | I cannot find the answer to this question in the provided document. |
| `E09` | easy | 1.0 | ✅ | 0.0 | ✅ | — | 41.5313 | 211.33 | 1513.03 | 117 | Unit II of Deep Learning (22AI603) covers Convolutional Neural Networks (CNNs). Specifically, it discusses: - … |
| `E10` | easy | 0.5 | ✅ | 0.0 | ✅ | ⚠️ | 35.3642 | 211.36 | 1552.26 | 11,125 | AI for Robotics course code and credit value are 22AI702 and 45 hours respectively. [Pages 126-127] |
| `H01` | hard | 0.5 | ✅ | 0.5 | ✅ | — | 42.8322 | 211.35 | 1585.95 | 103,244 | Unit I covers Introduction, Need for Machine Learning- Examples of machine learning applications- Machine Lear… |
| `H02` | hard | 0.0 | ✅ | 1.0 | ✅ | — | 21.1179 | 211.35 | 1624.22 | 19 | The Professional Core (PC) category has a total of 15 credits per semester and allocates 40% of the total cred… |
| `H03` | hard | 0.5 | ✅ | 0.0 | ✅ | ⚠️ | 39.9526 | 211.35 | 1640.37 | 103 | Unit IV covers Support Vector Machines and Decision Trees. Specifically, it lists ID4, C4.5, and CART as Decis… |
| `H04` | hard | 0.5 | ✅ | 0.0 | ✅ | ⚠️ | 36.7365 | 211.35 | 1677.32 | 207 | Grover’s Algorithm and Quantum Key Distribution (BB84) are listed in 22AI029 Quantum Computing. [Pages 19] |
| `H05` | hard | 0.0 | ✅ | 0.0 | ✅ | ⚠️ | 17.199 | 211.35 | 1711.8 | 19 | Employability Enhancement Courses (EEC) are assigned a total of 2 credits and represent 10% of the total credi… |
| `H06` | hard | 0.0 | ✅ | 0.0 | ❌ | — | 27.9251 | 211.35 | 1727.26 | 244 | I cannot find the answer to this question in the provided document. |
| `H07` | hard | 0.0 | ✅ | 0.0 | ✅ | ⚠️ | 42.0545 | 211.35 | 1755.05 | 111 | In 22AI601 Natural Language Processing, UNIT IV covers TF-IDF and Word2vec, and a similarity measure mentioned… |
| `H08` | hard | 0.0 | ✅ | 0.0 | ✅ | — | 92.3717 | 211.38 | 1779.22 | 19 | According to the Summary of Credit Distribution, the total credit allocation for each semester from I to VIII … |
| `H09` | hard | 0.5 | ✅ | 0.0 | ✅ | — | 89.9065 | 211.36 | 1876.6 | 117 | Popular CNN architectures listed in Unit II of 22AI603 Deep Learning are ResNet and AlexNet. RNN sequence mode… |
| `H10` | hard | 0.0 | ❌ | 0.0 | ✅ | ⚠️ | 18.711 | 211.36 | 1914.42 | 11 | The VII Semester includes the Employability Enhancement Course (EEC) and Professional Core (PC). The total num… |
| `O01` | out_of_document | 1.0 | N/A | 0.5 | ✅ | — | 28.3553 | 211.36 | 1930.08 | — | The duration of the B.Tech programme is not specified in the given PDF excerpts. [Page 1] |
| `O02` | out_of_document | 1.0 | N/A | 1.0 | ✅ | — | 34.2658 | 211.36 | 1950.46 | — | I cannot find the answer to this question in the provided document. |
| `O03` | out_of_document | 1.0 | N/A | 1.0 | ✅ | — | 0.0059 | 211.36 | 1950.46 | — | I cannot find the answer to this question in the provided document. |
| `O04` | out_of_document | 0.0 | N/A | 0.0 | ❌ | ⚠️ | 49.9825 | 211.37 | 1851.02 | — | The semester final exams are scheduled for Semester II, specifically during the VIII Semester examination peri… |
| `O05` | out_of_document | 1.0 | N/A | 1.0 | ✅ | — | 39.2527 | 211.43 | 1899.26 | — | I cannot find the answer to this question in the provided document. |
