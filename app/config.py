import os
from pathlib import Path

APP_NAME = os.getenv("APP_NAME", "OptoPredict API")
APP_VERSION = os.getenv("APP_VERSION", "0.2.0")
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", "./storage")).resolve()
DATA_DIR = STORAGE_DIR / "datasets"
ARTIFACT_DIR = STORAGE_DIR / "artifacts"
REPORT_DIR = STORAGE_DIR / "reports"
DB_PATH = STORAGE_DIR / "optopredict.sqlite3"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "2048"))
DANDI_MAX_IMPORT_MB = int(os.getenv("DANDI_MAX_IMPORT_MB", "512"))
CORS_ORIGINS = [
    x.strip() for x in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://localhost:3000"
    ).split(",") if x.strip()
]

for directory in (DATA_DIR, ARTIFACT_DIR, REPORT_DIR):
    directory.mkdir(parents=True, exist_ok=True)
