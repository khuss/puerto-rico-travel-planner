import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
INDEX = DATA / "index"

# Embeddings: "st" = sentence-transformers (default), "tfidf" = offline fallback for testing
EMBEDDER = os.getenv("EMBEDDER", "st")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# LLM: Claude (Anthropic) if ANTHROPIC_API_KEY is set, otherwise OpenAI if OPENAI_API_KEY is set
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LLM_PROVIDER = "anthropic" if ANTHROPIC_API_KEY else ("openai" if OPENAI_API_KEY else None)
LLM_MODEL = ANTHROPIC_MODEL if LLM_PROVIDER == "anthropic" else OPENAI_MODEL
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

CHUNK_CHARS = int(os.getenv("CHUNK_CHARS", "1200"))
TOP_K = int(os.getenv("TOP_K", "5"))
