"""SQLite helpers for prediction history.

The database file lives at database/history.db and is created automatically
the first time a connection is opened.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DATABASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = DATABASE_DIR / "history.db"


def get_connection() -> sqlite3.Connection:
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db() -> None:
    """Create history.db and the predictions table if needed."""
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email_text TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at DESC)"
        )
        connection.commit()


def save_prediction(email_text: str, prediction: str, confidence: float) -> None:
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO predictions (email_text, prediction, confidence, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (email_text, prediction, float(confidence), created_at),
        )
        connection.commit()


def fetch_history(limit: int = 200) -> list[sqlite3.Row]:
    with get_connection() as connection:
        cursor = connection.execute(
            """
            SELECT id, email_text, prediction, confidence, created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        )
        return cursor.fetchall()


def clear_history() -> None:
    with get_connection() as connection:
        connection.execute("DELETE FROM predictions")
        connection.commit()
