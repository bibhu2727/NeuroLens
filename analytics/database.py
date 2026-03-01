"""
SQLite Multi-Session History Database
=======================================
Stores session data in a local SQLite database for tracking
performance across multiple sessions over days/weeks.

Tables:
- sessions: session metadata (id, start, end, duration, grade)
- session_metrics: per-session aggregated metrics
- session_events: timestamped events within a session (for replay)

Enables the Streamlit dashboard to show historical trends.
"""

import sqlite3
import json
import os
import time
from datetime import datetime


DB_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sessions.db")


def get_connection(db_path: str = DB_FILE) -> sqlite3.Connection:
    """Get a connection to the sessions database, creating tables if needed."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    _create_tables(conn)
    return conn


def _create_tables(conn: sqlite3.Connection):
    """Create database tables if they don't exist."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            start_time TEXT NOT NULL,
            end_time TEXT,
            duration_seconds REAL DEFAULT 0,
            productivity_score REAL DEFAULT 0,
            grade TEXT DEFAULT 'N/A',
            total_blinks INTEGER DEFAULT 0,
            blinks_per_minute REAL DEFAULT 0,
            avg_attention_score REAL DEFAULT 0,
            avg_ear REAL DEFAULT 0,
            focused_time REAL DEFAULT 0,
            inattentive_time REAL DEFAULT 0,
            drowsy_time REAL DEFAULT 0,
            drowsy_episodes INTEGER DEFAULT 0,
            phone_time REAL DEFAULT 0,
            phone_episodes INTEGER DEFAULT 0,
            focus_percentage REAL DEFAULT 0,
            dominant_emotion TEXT DEFAULT 'Neutral',
            feedback TEXT DEFAULT '[]'
        );

        CREATE TABLE IF NOT EXISTS session_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            timestamp REAL NOT NULL,
            elapsed REAL NOT NULL,
            event_type TEXT NOT NULL,
            data TEXT DEFAULT '{}',
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        );

        CREATE INDEX IF NOT EXISTS idx_sessions_start
            ON sessions(start_time);
        CREATE INDEX IF NOT EXISTS idx_events_session
            ON session_events(session_id);
    """)
    conn.commit()


def save_session(summary: dict, productivity: dict,
                 history: list = None, db_path: str = DB_FILE) -> int:
    """
    Save a completed session to the database.

    Parameters
    ----------
    summary : dict
        Output from SessionTracker.get_summary().
    productivity : dict
        Output from calculate_productivity_score().
    history : list, optional
        List of timestamped event dicts from SessionTracker.get_history().
    db_path : str
        Path to the database file.

    Returns
    -------
    int
        The session ID.
    """
    conn = get_connection(db_path)

    now = datetime.now().isoformat()
    start_time = datetime.fromtimestamp(
        time.time() - summary.get("session_duration", 0)
    ).isoformat()

    cursor = conn.execute("""
        INSERT INTO sessions (
            start_time, end_time, duration_seconds,
            productivity_score, grade,
            total_blinks, blinks_per_minute,
            avg_attention_score, avg_ear,
            focused_time, inattentive_time,
            drowsy_time, drowsy_episodes,
            phone_time, phone_episodes,
            focus_percentage, feedback
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        start_time, now, summary.get("session_duration", 0),
        productivity.get("score", 0), productivity.get("grade", "N/A"),
        summary.get("total_blinks", 0), summary.get("blinks_per_minute", 0),
        summary.get("avg_attention_score", 0), summary.get("avg_ear", 0),
        summary.get("focused_time", 0), summary.get("inattentive_time", 0),
        summary.get("drowsy_time", 0), summary.get("drowsy_episodes", 0),
        summary.get("phone_time", 0), summary.get("phone_episodes", 0),
        summary.get("focus_percentage", 0),
        json.dumps(productivity.get("feedback", []))
    ))

    session_id = cursor.lastrowid

    # Save key events (blinks, drowsy episodes, phone episodes)
    if history:
        events = []
        for record in history:
            if record.get("blink") or record.get("is_drowsy") or record.get("is_using_phone"):
                event_type = "blink" if record.get("blink") else (
                    "drowsy" if record.get("is_drowsy") else "phone"
                )
                events.append((
                    session_id,
                    record.get("timestamp", 0),
                    record.get("elapsed", 0),
                    event_type,
                    json.dumps({
                        "attention_score": record.get("attention_score", 0),
                        "ear": record.get("ear", 0),
                        "direction": record.get("direction", "")
                    })
                ))

        if events:
            conn.executemany("""
                INSERT INTO session_events
                    (session_id, timestamp, elapsed, event_type, data)
                VALUES (?, ?, ?, ?, ?)
            """, events)

    conn.commit()
    conn.close()
    return session_id


def get_all_sessions(db_path: str = DB_FILE, limit: int = 50) -> list:
    """
    Retrieve all sessions, most recent first.

    Returns list of dicts.
    """
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT * FROM sessions ORDER BY start_time DESC LIMIT ?",
        (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_session_events(session_id: int, db_path: str = DB_FILE) -> list:
    """Retrieve events for a specific session."""
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT * FROM session_events WHERE session_id = ? ORDER BY elapsed",
        (session_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_weekly_stats(db_path: str = DB_FILE) -> dict:
    """
    Get aggregated statistics for the last 7 days.

    Returns
    -------
    dict
        Keys: total_sessions, avg_productivity, total_focus_time,
              avg_focus_percentage, total_drowsy_episodes, total_phone_episodes
    """
    conn = get_connection(db_path)
    row = conn.execute("""
        SELECT
            COUNT(*) as total_sessions,
            COALESCE(AVG(productivity_score), 0) as avg_productivity,
            COALESCE(SUM(focused_time), 0) as total_focus_time,
            COALESCE(AVG(focus_percentage), 0) as avg_focus_percentage,
            COALESCE(SUM(drowsy_episodes), 0) as total_drowsy_episodes,
            COALESCE(SUM(phone_episodes), 0) as total_phone_episodes
        FROM sessions
        WHERE start_time >= datetime('now', '-7 days')
    """).fetchone()
    conn.close()

    return dict(row) if row else {}
