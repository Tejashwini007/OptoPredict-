
import os
from contextlib import contextmanager
from datetime import datetime, timezone

import psycopg
from psycopg.rows import dict_row


def now_iso():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connection():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError("DATABASE_URL is not configured.")

    conn = psycopg.connect(
        database_url,
        row_factory=dict_row,
        connect_timeout=20,
        sslmode="require",
    )

    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    statements = [
        """
        CREATE TABLE IF NOT EXISTS datasets (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            path TEXT NOT NULL,
            metadata TEXT NOT NULL,
            uploaded_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS preprocessing (
            id TEXT PRIMARY KEY,
            dataset_id TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            config TEXT NOT NULL,
            result_path TEXT,
            n_samples INTEGER,
            n_features INTEGER,
            error TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS models (
            id TEXT PRIMARY KEY,
            name TEXT,
            algorithm TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            preprocessing_run_id TEXT NOT NULL,
            hyperparameters TEXT NOT NULL,
            artifact_path TEXT,
            metrics TEXT,
            feature_importances TEXT,
            evaluation TEXT,
            error TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id TEXT PRIMARY KEY,
            model_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            stimulation TEXT NOT NULL,
            result TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS reports (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            format TEXT NOT NULL,
            path TEXT NOT NULL
        )
        """,
    ]

    with connection() as conn:
        for statement in statements:
            conn.execute(statement)


def _convert_query(query):
    return query.replace("?", "%s")


def fetch_one(query, params=()):
    with connection() as conn:
        row = conn.execute(
            _convert_query(query), params
        ).fetchone()
        return dict(row) if row else None


def fetch_all(query, params=()):
    with connection() as conn:
        rows = conn.execute(
            _convert_query(query), params
        ).fetchall()
        return [dict(row) for row in rows]


def execute(query, params=()):
    with connection() as conn:
        conn.execute(_convert_query(query), params)
