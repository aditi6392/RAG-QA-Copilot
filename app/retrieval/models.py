"""
Shared data models for the retrieval pipeline.
Kept in a separate module to avoid circular imports between
retriever.py and context_filter.py.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class RetrievedChunk:
    """A single retrieved document chunk with relevance metadata."""
    content: str
    source: str
    score: float
    metadata: dict = field(default_factory=dict)
