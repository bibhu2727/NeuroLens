"""
FastAPI REST API
=================
REST API for the AI Attention & Drowsiness Detection System.

Endpoints:
- GET  /health                  — Health check
- GET  /sessions                — List all saved sessions
- GET  /sessions/{id}           — Get specific session details
- GET  /sessions/{id}/events    — Get events for a session
- GET  /stats/weekly            — Weekly aggregated statistics
- POST /sessions                — Save a session (for external integrations)

Usage:
    uvicorn api:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import json

from analytics.database import (
    get_all_sessions, get_session_events, get_weekly_stats, save_session
)
from utils.productivity import calculate_productivity_score

app = FastAPI(
    title="AI Attention & Drowsiness Detection API",
    description="REST API for accessing session data and analytics",
    version="1.0.0",
)

# CORS — allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic models ────────────────────────────────────────────────────────
class SessionInput(BaseModel):
    """Input model for saving a session via API."""
    session_duration: float = 0
    total_blinks: int = 0
    blinks_per_minute: float = 0
    avg_attention_score: float = 0
    avg_ear: float = 0
    focused_time: float = 0
    inattentive_time: float = 0
    drowsy_time: float = 0
    drowsy_episodes: int = 0
    phone_time: float = 0
    phone_episodes: int = 0
    focus_percentage: float = 0


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "1.0.0"


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Health check endpoint."""
    return HealthResponse()


@app.get("/sessions")
def list_sessions(limit: int = 50):
    """List all saved sessions, most recent first."""
    sessions = get_all_sessions(limit=limit)
    # Parse JSON feedback field
    for s in sessions:
        if isinstance(s.get("feedback"), str):
            try:
                s["feedback"] = json.loads(s["feedback"])
            except json.JSONDecodeError:
                s["feedback"] = []
    return {"sessions": sessions, "count": len(sessions)}


@app.get("/sessions/{session_id}")
def get_session(session_id: int):
    """Get details of a specific session."""
    sessions = get_all_sessions(limit=1000)
    session = next((s for s in sessions if s["id"] == session_id), None)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    if isinstance(session.get("feedback"), str):
        try:
            session["feedback"] = json.loads(session["feedback"])
        except json.JSONDecodeError:
            session["feedback"] = []

    return session


@app.get("/sessions/{session_id}/events")
def get_events(session_id: int):
    """Get events for a specific session."""
    events = get_session_events(session_id)
    for e in events:
        if isinstance(e.get("data"), str):
            try:
                e["data"] = json.loads(e["data"])
            except json.JSONDecodeError:
                e["data"] = {}
    return {"events": events, "count": len(events)}


@app.get("/stats/weekly")
def weekly_stats():
    """Get aggregated statistics for the last 7 days."""
    stats = get_weekly_stats()
    return stats


@app.post("/sessions")
def create_session(session_input: SessionInput):
    """
    Save a session from an external source.
    Automatically computes productivity score.
    """
    summary = session_input.model_dump()
    productivity = calculate_productivity_score(summary)
    session_id = save_session(summary, productivity)
    return {
        "session_id": session_id,
        "productivity_score": productivity["score"],
        "grade": productivity["grade"],
        "feedback": productivity["feedback"],
    }
