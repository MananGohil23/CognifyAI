"""Central configuration: environment loading and filesystem paths.

Keeping paths and model names in one place means the rest of the package never
has to guess where data lives or duplicate default values.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Repository root (one level above the `app` package).
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env once, as early as possible, before any module reads configuration.
load_dotenv(BASE_DIR / ".env", override=True)

# Runtime data lives outside the package, under ./data by default.
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
UPLOADS_DIR = Path(os.getenv("UPLOADS_DIR", str(DATA_DIR / "uploads")))
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", str(DATA_DIR / "chroma_db"))

# Vector store + embedding configuration.
COLLECTION_NAME = "rbi_publications"
EMBED_MODEL = "all-MiniLM-L6-v2"

# Static web assets.
WEB_DIR = Path(__file__).resolve().parent / "web"
