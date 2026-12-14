"""Central configuration for PolicyLens. Everything here can be overridden with env vars."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_policies")
DATA_DIR = os.path.join(BASE_DIR, "data")
FEEDBACK_FILE = os.path.join(DATA_DIR, "feedback.jsonl")

# ---- Embeddings -------------------------------------------------------------
# "auto"  -> use sentence-transformers if installed (and model downloadable), else offline TF-IDF
# "st"    -> force sentence-transformers (fails loudly if unavailable)
# "local" -> force the offline TF-IDF embedder (no downloads, no internet needed)
EMBEDDER = os.getenv("POLICYLENS_EMBEDDER", "auto")
ST_MODEL = os.getenv("POLICYLENS_ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ---- Retrieval --------------------------------------------------------------
# RELEVANCE_THRESHOLD: chunks scoring below this are NEVER passed to the answer stage.
# Scores are not comparable across embedders, so each backend has its own calibrated default.
# Override with RELEVANCE_THRESHOLD=0.xx. Re-calibrate with:  python evaluate.py --sweep
DEFAULT_THRESHOLDS = {
    "st": 0.40,     # MiniLM cosine similarity (short query vs. clause)
    "local": 0.50,  # blended TF-IDF cosine + weighted term coverage (plateau 0.40-0.60 on the test set)
}
TOP_K = 6                 # candidates examined per question
MAX_SOURCES = 4           # max clauses shown / sent to the answer stage
SCORE_MARGIN = 0.85       # keep hits scoring >= SCORE_MARGIN * best hit (drops weak tail)


def relevance_threshold(backend: str) -> float:
    env = os.getenv("RELEVANCE_THRESHOLD")
    if env:
        try:
            return float(env)
        except ValueError:
            pass
    return DEFAULT_THRESHOLDS.get(backend, 0.5)


# ---- LLM (optional) ---------------------------------------------------------
# Without an API key the app runs in pure "extractive RAG" mode: answers are assembled
# directly from retrieved clauses. With a key, the LLM only rewrites retrieved text into
# plain language, and its output is verified against the retrieved clauses.
LLM_PROVIDER = os.getenv("POLICYLENS_LLM", "auto")   # auto | gemini | openai | none
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LLM_TIMEOUT = 30
