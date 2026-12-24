import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

# Application
APP_NAME = "Quiet Orbit"

# AI Provider
AI_PROVIDER = os.getenv("AI_PROVIDER", "openai").strip().lower()

SUPPORTED_PROVIDERS = {"openai", "gemini"}

if AI_PROVIDER not in SUPPORTED_PROVIDERS:
    raise ValueError(f"Unsupported AI_PROVIDER: {AI_PROVIDER}. Choose one of: {', '.join(sorted(SUPPORTED_PROVIDERS))}")

# Zendesk Help Center
ZENDESK_BASE_URL = "https://support.optisigns.com"
ZENDESK_LOCALE = "en-us"
ZENDESK_PAGE_SIZE = 100

# Initial scrape target
SCRAPE_LIMIT = 30

# Storage
DATA_DIR = PROJECT_ROOT / "data"
ARTICLES_DIR = DATA_DIR / "articles"

MANIFESTS_DIR = DATA_DIR / "manifests"
OPENAI_MANIFEST_FILE = MANIFESTS_DIR / "openai.json"
GEMINI_MANIFEST_FILE = MANIFESTS_DIR / "gemini.json"

# Backward-compatible default manifest
MANIFEST_FILE = (OPENAI_MANIFEST_FILE if AI_PROVIDER == "openai" else GEMINI_MANIFEST_FILE)

LOGS_DIR = PROJECT_ROOT / "logs"

# HTTP
REQUEST_TIMEOUT = 30
REQUEST_DELAY = 0.2


def ensure_directories():
    """Create application data directories."""
    ARTICLES_DIR.mkdir(parents=True, exist_ok=True)
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
