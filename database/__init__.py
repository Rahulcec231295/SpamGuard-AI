"""SQLite prediction-history package.

Importing this package (or calling init_db) creates database/history.db
and the predictions table if they do not already exist.
"""

from .history_store import (
    DATABASE_DIR,
    DATABASE_PATH,
    clear_history,
    fetch_history,
    get_connection,
    init_db,
    save_prediction,
)

__all__ = [
    "DATABASE_DIR",
    "DATABASE_PATH",
    "clear_history",
    "fetch_history",
    "get_connection",
    "init_db",
    "save_prediction",
]
