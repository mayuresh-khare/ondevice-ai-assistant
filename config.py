"""
Centralized configuration for OnDevice AI Assistant.

All paths, Ollama runtime settings, retrieval parameters, generation options,
and prompt instructions live here so other modules (app.py, evaluation.py, etc.)
never hardcode values.

Target environment: Windows | Python 3.13.5 | 8 GB RAM | Intel integrated graphics
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Application Metadata
# ---------------------------------------------------------------------------
APP_TITLE = "OnDevice AI Assistant"
APP_SUBTITLE = (
    "Fully local, document-based question answering powered by "
    "TF-IDF retrieval and Ollama (qwen2.5:1.5b)."
)

# ---------------------------------------------------------------------------
# Project Paths (Windows-compatible via pathlib)
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent

DATA_DIR: Path = BASE_DIR / "data"
INDEX_DIR: Path = DATA_DIR / "index"
EVALUATION_DIR: Path = BASE_DIR / "evaluation"
UNIVERSITY_RESEARCH_DIR: Path = BASE_DIR / "university_research"
SCREENSHOTS_DIR: Path = BASE_DIR / "screenshots"

DEFAULT_PDF_PATH: Path = DATA_DIR / "curriculum.pdf"

# Retrieval index filenames (matches ingest.py)
VECTORIZER_FILENAME = "tfidf_vectorizer.joblib"
MATRIX_FILENAME = "tfidf_matrix.joblib"
CHUNKS_FILENAME = "chunks.json"
METADATA_FILENAME = "index_meta.json"

# ---------------------------------------------------------------------------
# Ollama Local Runtime Settings
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_GENERATE_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"

OLLAMA_MODEL = "qwen2.5:1.5b"
OLLAMA_TIMEOUT_SECONDS = 120   # CPU inference can be slower on integrated graphics
OLLAMA_KEEP_ALIVE = "5m"       # unload model after 5 min idle to free laptop RAM

# ---------------------------------------------------------------------------
# Document Chunking & TF-IDF Index Settings (matches ingest.py defaults)
# ---------------------------------------------------------------------------
CHUNK_SIZE = 500               # approximate words per chunk
CHUNK_OVERLAP = 80             # overlapping words between consecutive chunks
MAX_TFIDF_FEATURES = 20_000    # caps vocabulary size for low memory usage

# ---------------------------------------------------------------------------
# Retrieval & Abstention Settings
# ---------------------------------------------------------------------------
TOP_K = 3                      # top passages passed to the LLM (keeps context small)
MAX_CONTEXT_CHARS = 5000       # trims excess prompt context for faster CPU inference

# Calibrated cosine similarity threshold on the header-stripped, section-aware
# TF-IDF index (17-question benchmark on data/curriculum.pdf):
#   - In-scope top-1 scores (9/9): 0.0847 ("minimum credits") to 0.3181
#   - Clearly off-topic scores: 0.0000 ("chocolate cake"), 0.0448 ("hostel fee"),
#     0.0544 ("capital of France"), 0.0601 ("stock price of Apple")
# Keyword-overlapping out-of-scope questions (e.g., "2022 FIFA World Cup",
# "duration of B.Tech programme") exceed 0.07 because words like "2022" or
# "B.Tech" appear in the PDF, so Layer 2 (strict LLM grounding) handles them.
SIMILARITY_THRESHOLD = 0.07

# Secondary relative-score filter applied after top-1 passes SIMILARITY_THRESHOLD:
# drops distant noise passages (e.g., unrelated electives) while keeping genuinely
# relevant supporting chunks for the 1.5B model and reducing prompt length.
MIN_RELATIVE_SCORE_RATIO = 0.70

# ---------------------------------------------------------------------------
# Conservative LLM Generation Options (tuned for 8 GB RAM / CPU inference)
# ---------------------------------------------------------------------------
OLLAMA_OPTIONS: dict[str, int | float] = {
    "temperature": 0.1,        # low randomness for factual, grounded answers
    "top_p": 0.9,              # standard nucleus sampling cap
    "num_ctx": 2560,           # fits 3 retrieved chunks + prompt + answer safely
    "num_predict": 256,        # keeps answers concise and latency reasonable
    "repeat_penalty": 1.1,     # reduces repetitive phrasing on small models
}

# ---------------------------------------------------------------------------
# Prompting & Grounding Instructions
# ---------------------------------------------------------------------------
NOT_FOUND_MESSAGE = (
    "I cannot find the answer to this question in the provided document."
)

SYSTEM_PROMPT = (
    "You are a factual academic document assistant. "
    "Answer the user's question in 1 to 3 complete sentences using ONLY facts "
    "explicitly written in the provided PDF excerpts. "
    "State the exact answer clearly and cite the supporting PDF page number(s) "
    "in square brackets at the end of your sentence (example: [Page 19]). "
    "Never reply with only a number or only a page citation. "
    "Do not use outside knowledge or guess. "
    f"If the excerpts do not explicitly contain the answer, reply with:\n"
    f"{NOT_FOUND_MESSAGE}"
)

# ---------------------------------------------------------------------------
# UI & Upload Safety Limits
# ---------------------------------------------------------------------------
MAX_UPLOAD_SIZE_MB = 25        # keeps in-memory PDF processing comfortable on 8 GB RAM
EXCERPT_PREVIEW_CHARS = 450    # default preview length shown in supporting passages
