"""Central configuration for MediScan AI."""
from pathlib import Path

# ---- Paths ----
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
DB_PATH = BASE_DIR / "mediscan.db"

# ---- Model / image settings ----
IMAGE_SIZE = 224
MODEL_VERSION = "v0.1-dev"
CLASS_NAMES = ["No Pneumonia Pattern", "Pneumonia Pattern"]

# ---- Training defaults (finalised in Phase 3) ----
RANDOM_SEED = 42

# ---- API settings ----
MAX_UPLOAD_MB = 10
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
API_HOST = "127.0.0.1"
API_PORT = 8000

DISCLAIMER = (
    "MediScan AI is an experimental educational prototype. It is NOT a medical "
    "device and must not be used for clinical diagnosis or treatment decisions."
)