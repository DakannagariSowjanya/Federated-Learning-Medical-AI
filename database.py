
import sqlite3
import json
from datetime import datetime

DATABASE = "predictions.db"


def get_connection():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                scores_json TEXT NOT NULL
            )
        """)


def save_prediction(scores):
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO predictions (created_at, scores_json)
            VALUES (?, ?)
            """,
            (
                datetime.now().astimezone().isoformat(
                    timespec="seconds"
                ),
                json.dumps(scores)
            )
        )


def get_predictions(limit=20):
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, created_at, scores_json
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

    history = []
    for row in rows:
        history.append({
            "id": row["id"],
            "created_at": row["created_at"],
            "scores": json.loads(row["scores_json"])
        })

    return history
