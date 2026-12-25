import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from app.config import DB_PATH

def now_iso():
    return datetime.now(timezone.utc).isoformat()

@contextmanager
def connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

def init_db():
    with connection() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS datasets (
          id TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL,
          metadata TEXT NOT NULL, uploaded_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS preprocessing (
          id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, status TEXT NOT NULL,
          created_at TEXT NOT NULL, config TEXT NOT NULL, result_path TEXT,
          n_samples INTEGER, n_features INTEGER, error TEXT
        );
        CREATE TABLE IF NOT EXISTS models (
          id TEXT PRIMARY KEY, name TEXT, algorithm TEXT NOT NULL, status TEXT NOT NULL,
          created_at TEXT NOT NULL, preprocessing_run_id TEXT NOT NULL,
          hyperparameters TEXT NOT NULL, artifact_path TEXT, metrics TEXT,
          feature_importances TEXT, evaluation TEXT, error TEXT
        );
        CREATE TABLE IF NOT EXISTS predictions (
          id TEXT PRIMARY KEY, model_id TEXT NOT NULL, created_at TEXT NOT NULL,
          stimulation TEXT NOT NULL, result TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS reports (
          id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL,
          format TEXT NOT NULL, path TEXT NOT NULL
        );
        """)

def fetch_one(query, params=()):
    with connection() as c:
        row = c.execute(query, params).fetchone()
        return dict(row) if row else None

def fetch_all(query, params=()):
    with connection() as c:
        return [dict(r) for r in c.execute(query, params).fetchall()]

def execute(query, params=()):
    with connection() as c:
        c.execute(query, params)
