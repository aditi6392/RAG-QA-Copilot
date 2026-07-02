"""
In-process session memory for the Valura QA Copilot.

Design decisions
----------------
- Server-side store (dict keyed by session_id) — simple, no Redis dependency.
- Each session holds a capped deque of (role, content) pairs.
- Memory is for conversation FLOW only — it never substitutes RAG retrieval.
- RAG context is injected fresh on every turn; history provides continuity
  so the LLM understands follow-up questions like "explain that further".

Session lifetime
----------------
Sessions live for the lifetime of the FastAPI process.
For production, swap the in-memory dict for Redis using the same interface.

Message structure stored per turn
-----------------------------------
  {"role": "user",      "content": "<original question>"}
  {"role": "assistant", "content": "<answer returned to caller>"}

NOTE: We store the *original* user question, NOT the RAG-augmented prompt.
      The RAG context is injected fresh each turn so outdated context never
      pollutes future turns through memory.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from threading import Lock
from typing import Deque

from app.prompts.builder import Message


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_HISTORY_TURNS: int = 5   # keep last N user+assistant pairs = 10 messages
MAX_CONTENT_CHARS: int = 800  # truncate very long turns to keep token budget lean


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class _Session:
    """Stores the conversation history for one session_id."""
    turns: Deque[tuple[str, str]] = field(
        default_factory=lambda: deque(maxlen=MAX_HISTORY_TURNS * 2)
    )
    # maxlen=N*2 because each turn is 2 messages (user + assistant)


# ---------------------------------------------------------------------------
# Thread-safe in-memory store
# ---------------------------------------------------------------------------

_store: dict[str, _Session] = {}
_lock = Lock()


def _get_or_create(session_id: str) -> _Session:
    with _lock:
        if session_id not in _store:
            _store[session_id] = _Session()
        return _store[session_id]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_history(session_id: str) -> list[Message]:
    """
    Return the conversation history for a session as a list of Message dicts.

    Suitable for direct insertion into the LLM message list between the
    system prompt and the current user turn.

    Example output:
        [
            {"role": "user",      "content": "What is SIP?"},
            {"role": "assistant", "content": "SIP is a Systematic Investment Plan…"},
            {"role": "user",      "content": "How does it differ from lump sum?"},
            {"role": "assistant", "content": "Lump sum is a one-time investment…"},
        ]
    """
    session = _get_or_create(session_id)
    history: list[Message] = []
    for role, content in session.turns:
        history.append({"role": role, "content": _truncate(content)})
    return history


def add_turn(session_id: str, user_message: str, assistant_message: str) -> None:
    """
    Append one complete turn (user question + assistant answer) to the session.

    Call this AFTER the LLM has responded successfully so failed turns
    don't pollute the history.
    """
    session = _get_or_create(session_id)
    with _lock:
        session.turns.append(("user",      user_message))
        session.turns.append(("assistant", assistant_message))


def clear_session(session_id: str) -> None:
    """Remove all history for a session."""
    with _lock:
        _store.pop(session_id, None)


def session_exists(session_id: str) -> bool:
    return session_id in _store


def get_turn_count(session_id: str) -> int:
    """Number of complete turns (user+assistant pairs) stored."""
    if session_id not in _store:
        return 0
    return len(_store[session_id].turns) // 2


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _truncate(text: str, max_chars: int = MAX_CONTENT_CHARS) -> str:
    """Truncate long messages to keep the token budget manageable."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "… [truncated]"
