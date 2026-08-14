import os


# ─────────────────────────────────────────
# Paths
# ─────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PAPERS_DIR = os.path.join(BASE_DIR, "papers")
VECTORDB_DIR = os.path.join(BASE_DIR, "vectordb")
MEMORY_DIR = os.path.join(BASE_DIR, "memory")

# ─────────────────────────────────────────
# RAG Settings
# ─────────────────────────────────────────
CHUNK_SIZE = 500          # characters per chunk
CHUNK_OVERLAP = 50        # overlap between chunks
TOP_K_RESULTS = 5         # how many chunks to retrieve

# ─────────────────────────────────────────
# Model Settings
# ─────────────────────────────────────────
CLAUDE_MODEL = "claude-sonnet-4-20250514"
MAX_TOKENS = 1000
