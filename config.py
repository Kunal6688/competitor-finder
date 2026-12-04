"""Settings, read from the .env file next to this script."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Fast, cheap model: reading pages, grounded search, turning text into JSON.
FAST_MODEL = os.getenv("FAST_MODEL", "gemini-3-flash-preview")
# Stronger model: scoring candidates and writing the final comparison.
SMART_MODEL = os.getenv("SMART_MODEL", "gemini-3.1-pro-preview")

# Limits that keep each run's cost predictable.
MAX_SERVICE_QUERIES = int(os.getenv("MAX_SERVICE_QUERIES", "5"))
MAX_CANDIDATES_TO_ENRICH = int(os.getenv("MAX_CANDIDATES_TO_ENRICH", "10"))
MIN_FIT_SCORE = int(os.getenv("MIN_FIT_SCORE", "6"))
PARALLEL_WORKERS = int(os.getenv("PARALLEL_WORKERS", "3"))

OUTPUT_DIR = BASE_DIR / "outputs"
