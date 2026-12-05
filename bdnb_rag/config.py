"""Single place for every setting shared by the pipeline scripts, the retriever and the API.

Values can be overridden with environment variables or a `.env` file at the project root
(see .env.example). Indexing (step 7) and search (step 8) MUST use the same embedding
settings, otherwise search quality silently drops: that's why they live here and nowhere else.
"""

from pathlib import Path
import os

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env")

# --- Data -----------------------------------------------------------------------
DATA_DIR = PROJECT_DIR / "data"
DB_PATH = Path(os.getenv("BDNB_DB_PATH", DATA_DIR / "bdnb.duckdb"))

# --- Vector database ----------------------------------------------------------------
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "bdnb")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None   # only for Qdrant Cloud (online demo)

# --- Online demo (Streamlit Community Cloud) ------------------------------------------
# CLOUD_DEMO=1: the interface downloads the DuckDB file and starts the API by itself (ui/cloud.py)
CLOUD_DEMO = os.getenv("CLOUD_DEMO", "0") == "1"
DATA_REPO = os.getenv("DATA_REPO", "ibtihelfr/bdnb-essonne-data")   # Hugging Face dataset

# --- Embeddings (changing these requires re-running step 7) ---------------------------
DENSE_MODEL = "minishlab/potion-multilingual-128M"
DENSE_DIM = 256
SPARSE_MODEL = "Qdrant/bm25"
BM25_LANGUAGE = "french"     # French stemming + stop words ("maisons" -> "maison")
BM25_AVG_LEN = 20            # average number of words in texte_embedding

# --- LLM: which one writes the answers ---------------------------------------------------
# "ollama" : local model on this PC (default, free, private, slow on a CPU)
# "openai" : any cloud API that speaks the OpenAI format. Used for the online demo, with
#            Google Gemini by default (free tier, key made with a simple Google account).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()

# --- Cloud LLM (OpenAI-compatible API: Google Gemini by default) -------------------------
# Other examples: Groq "https://api.groq.com/openai/v1" + "openai/gpt-oss-120b",
#                 Mistral "https://api.mistral.ai/v1" + "mistral-small-latest".
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gemini-3.5-flash-lite")
LLM_API_KEY = (os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY")
               or os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY", ""))

# --- Local LLM (Ollama) --------------------------------------------------------------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
# "instruct" variant: answers directly. Plain "qwen3:4b" is the THINKING variant: it always
# writes a long hidden reasoning first (measured: 1,500 tokens = 4 min 40 s on this CPU).
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:4b-instruct")   # ~2.5 GB, good French
LLM_MAX_ANSWER_TOKENS = 350   # safety cap on the length of a generated answer
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", "6144"))  # context window (tokens) - more = slower on CPU
LLM_TIMEOUT_S = 300
LLM_KEEP_ALIVE = os.getenv("LLM_KEEP_ALIVE", "30m")  # keep the model in RAM between questions

# --- API (step 10) -----------------------------------------------------------------
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")   # used by the tests and the UI

# --- Hybrid search -----------------------------------------------------------------
PREFETCH_LIMIT = 50          # candidates taken from EACH search (dense, bm25) before fusion
RRF_K = 60                   # standard RRF constant: score = weight / (k + rank)
# Fusion weights (dense, bm25). BM25 slightly lower: it has false friends
# ("mal isolé" -> "Bd du Mal de Lattre", "maison ancienne" -> "Rue de l'Ancienne Poste").
RRF_WEIGHTS = (1.0, 0.8)
# Query routing: address-like queries ("6 rue ...") use BM25 ONLY. The dense model doesn't
# understand addresses, and with RRF a document present in both lists (same street name,
# other town) beats the exact address found by BM25 alone. Measured in 08_test_retriever.
