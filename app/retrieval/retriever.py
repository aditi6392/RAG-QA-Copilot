"""
Retrieval pipeline for the Valura QA Copilot RAG system.

Four layers of processing produce clean, high-signal context for the LLM:

  Layer 0  Content utilities  — whitespace normalisation, noise rejection
  Layer 1  Query normalisation — lowercase, stopword stripping
  Layer 2  Retrieval          — semantic (Chroma) + optional BM25/RRF hybrid
  Layer 3  Re-ranking         — optional cross-encoder refinement
  Layer 4  Context filtering  — quality filter → semantic dedup →
                                score-gap filter → token budget enforcement

Public API (unchanged):
  retrieve(query, top_k, score_threshold, debug, ...) -> list[RetrievedChunk]
  format_context(chunks)                              -> str
"""
from __future__ import annotations

import logging
import re
import string
from typing import TYPE_CHECKING

from langchain_core.documents import Document

from app.config import settings
from app.retrieval.models import RetrievedChunk
from app.retrieval.vector_store import get_vector_store
from app.retrieval.context_filter import filter_chunks, DEFAULT_MAX_TOKENS

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_CONTEXT_CHARS: int = 10_000
MIN_CONTENT_CHARS: int = 30
FALLBACK_MESSAGE: str = "No relevant context found in Valura knowledge base."

# RRF constant — 60 is the standard value from the original paper.
# Higher k reduces the impact of rank differences between the two lists.
_RRF_K: int = 60

# English stopwords — lightweight, no NLTK dependency required.
_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "that",
    "this", "these", "those", "it", "its", "i", "you", "we", "they", "he",
    "she", "not", "no", "so", "as", "up", "out", "about", "into", "than",
    "then", "there", "what", "which", "who", "how", "when", "where", "why",
    "all", "any", "each", "also", "just", "more", "very", "well",
})


# ---------------------------------------------------------------------------
# RetrievedChunk is defined in app.retrieval.models — imported above.
# Re-exported here for backward compatibility so existing callers that do
#   from app.retrieval.retriever import RetrievedChunk
# continue to work without changes.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# ── LAYER 0: Content utilities (shared by all paths) ─────────────────────
# ---------------------------------------------------------------------------

def _clean_content(text: str) -> str:
    """Normalise whitespace and collapse excessive blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def _is_meaningful(text: str) -> bool:
    """Return True when a chunk contains substantive text."""
    stripped = text.strip()
    return len(stripped) >= MIN_CONTENT_CHARS and bool(re.search(r"[A-Za-z]{3,}", stripped))


def _deduplicate(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Remove chunks that share the same opening 200-character fingerprint."""
    seen: set[str] = set()
    unique: list[RetrievedChunk] = []
    for chunk in chunks:
        fingerprint = re.sub(r"\s+", " ", chunk.content[:200].lower()).strip()
        if fingerprint not in seen:
            seen.add(fingerprint)
            unique.append(chunk)
    return unique


def _normalize_score(score: float) -> float:
    """Clamp a raw Chroma relevance score to [0, 1]."""
    return max(0.0, min(1.0, float(score)))


# ---------------------------------------------------------------------------
# ── LAYER 1: Query normalisation ─────────────────────────────────────────
# ---------------------------------------------------------------------------

def normalize_query(query: str) -> str:
    """
    Clean and normalise a raw query string before retrieval.

    Steps applied in order:
      1. Lowercase
      2. Strip punctuation (keep hyphens and apostrophes — useful in QA terms
         like "end-to-end" or "can't")
      3. Collapse whitespace
      4. Remove English stopwords

    The normalised query is used for *retrieval* only; the original query is
    preserved for display and LLM prompts so the LLM sees natural language.

    Examples:
      "What are the Test Cases for Login?"
        → "test cases login"
      "How do I reproduce the NULL pointer bug?"
        → "reproduce null pointer bug"
    """
    # 1. Lowercase
    q = query.lower()

    # 2. Remove punctuation except hyphens and apostrophes inside words
    #    e.g. "end-to-end" → keep, "test!" → strip "!"
    q = re.sub(r"[^\w\s\'-]", " ", q)
    # Clean up leftover isolated hyphens/apostrophes
    q = re.sub(r"(?<!\w)['\-]|['\-](?!\w)", " ", q)

    # 3. Collapse whitespace
    q = re.sub(r"\s+", " ", q).strip()

    # 4. Remove stopwords
    tokens = [t for t in q.split() if t not in _STOPWORDS]

    return " ".join(tokens) if tokens else query.lower().strip()


# ---------------------------------------------------------------------------
# ── LAYER 2: Hybrid retrieval (semantic + BM25 keyword via RRF) ──────────
# ---------------------------------------------------------------------------

def _semantic_search(
    query: str,
    fetch_k: int,
) -> list[tuple[Document, float]]:
    """Run a semantic similarity search against ChromaDB."""
    store = get_vector_store()
    return store.similarity_search_with_relevance_scores(query=query, k=fetch_k)


def _bm25_search(
    query: str,
    fetch_k: int,
) -> list[tuple[Document, float]]:
    """
    Run a BM25 keyword search over the documents currently in Chroma.

    BM25 is imported lazily so the app still starts when rank_bm25 is not
    installed — hybrid mode simply degrades to semantic-only in that case.

    ChromaDB does not expose BM25 natively, so we:
      1. Pull all stored documents (or a reasonable ceiling)
      2. Build an in-memory BM25 index
      3. Return the top-k by BM25 score
    """
    try:
        from rank_bm25 import BM25Okapi  # type: ignore[import]
    except ImportError:
        logger.warning(
            "rank_bm25 not installed — BM25 keyword search unavailable. "
            "Install with: pip install rank-bm25"
        )
        return []

    store = get_vector_store()

    # Retrieve a broad set of candidates for the BM25 index.
    # Using a larger k here is intentional; BM25 is fast and cheap.
    raw = store.similarity_search(query="", k=500)  # "" returns arbitrary docs
    if not raw:
        return []

    # Tokenise documents — simple whitespace split, lowercased
    corpus_tokens = [doc.page_content.lower().split() for doc in raw]
    bm25 = BM25Okapi(corpus_tokens)

    query_tokens = query.lower().split()
    scores: list[float] = bm25.get_scores(query_tokens).tolist()

    # Pair each doc with its BM25 score and return the top-k
    paired = sorted(zip(raw, scores), key=lambda x: x[1], reverse=True)
    top = paired[:fetch_k]

    # Normalise BM25 scores to [0, 1] for consistent downstream handling
    max_score = top[0][1] if top and top[0][1] > 0 else 1.0
    return [(doc, score / max_score) for doc, score in top]


def _reciprocal_rank_fusion(
    semantic: list[tuple[Document, float]],
    keyword: list[tuple[Document, float]],
    k: int = _RRF_K,
) -> list[tuple[Document, float]]:
    """
    Fuse two ranked lists with Reciprocal Rank Fusion.

    RRF score for document d = Σ 1 / (k + rank_in_list(d))

    Documents are identified by their page_content fingerprint so we don't
    need stable IDs across the two result sets.

    Returns:
        Combined list sorted by RRF score descending, each paired with its
        normalised RRF score in (0, 1].
    """
    rrf_scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    def _fp(doc: Document) -> str:
        return re.sub(r"\s+", " ", doc.page_content[:200].lower()).strip()

    for rank, (doc, _) in enumerate(semantic, start=1):
        fp = _fp(doc)
        rrf_scores[fp] = rrf_scores.get(fp, 0.0) + 1.0 / (k + rank)
        doc_map[fp] = doc

    for rank, (doc, _) in enumerate(keyword, start=1):
        fp = _fp(doc)
        rrf_scores[fp] = rrf_scores.get(fp, 0.0) + 1.0 / (k + rank)
        doc_map[fp] = doc

    sorted_fps = sorted(rrf_scores, key=lambda fp: rrf_scores[fp], reverse=True)

    # Normalise RRF scores to [0, 1] using the max observed value
    max_rrf = rrf_scores[sorted_fps[0]] if sorted_fps else 1.0

    return [
        (doc_map[fp], rrf_scores[fp] / max_rrf)
        for fp in sorted_fps
    ]


# ---------------------------------------------------------------------------
# ── LAYER 3: Cross-encoder re-ranking ────────────────────────────────────
# ---------------------------------------------------------------------------

def _rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int,
) -> list[RetrievedChunk]:
    """
    Re-score and re-order chunks using a cross-encoder model.

    The cross-encoder jointly encodes (query, passage) pairs, producing a
    relevance score that is substantially more accurate than bi-encoder
    cosine similarity for QA tasks.

    Model: cross-encoder/ms-marco-MiniLM-L-6-v2
      - ~22 MB download on first use
      - ~50–100 ms per batch on CPU — acceptable for production RAG

    Graceful degradation: if sentence-transformers is not installed,
    the original score-sorted list is returned unchanged with a log warning.
    """
    try:
        from sentence_transformers import CrossEncoder  # type: ignore[import]
    except ImportError:
        logger.warning(
            "sentence-transformers not installed — re-ranking skipped. "
            "Install with: pip install sentence-transformers"
        )
        return chunks[:top_k]

    if not chunks:
        return chunks

    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    pairs = [(query, chunk.content) for chunk in chunks]
    scores: list[float] = model.predict(pairs).tolist()  # type: ignore[union-attr]

    # Attach cross-encoder scores (overwrite the embedding similarity score
    # so downstream consumers always see the best available relevance signal)
    reranked = sorted(
        [
            RetrievedChunk(
                content=chunk.content,
                source=chunk.source,
                score=round(float(score), 4),
                metadata={**chunk.metadata, "reranked": True, "original_score": chunk.score},
            )
            for chunk, score in zip(chunks, scores)
        ],
        key=lambda c: c.score,
        reverse=True,
    )

    return reranked[:top_k]


# ---------------------------------------------------------------------------
# ── Debug logging ─────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def _debug_log(
    original_query: str,
    normalised_query: str,
    raw_results: list[tuple[Document, float]],
    final_chunks: list[RetrievedChunk],
    score_threshold: float,
    hybrid: bool,
    rerank: bool,
    filter_stats: str = "",
) -> None:
    sep = "─" * 65
    print(f"\n{sep}")
    print("[RETRIEVER DEBUG]")
    print(f"  Original query   : {original_query!r}")
    print(f"  Normalised query : {normalised_query!r}")
    print(f"  Hybrid mode      : {hybrid}")
    print(f"  Re-ranking       : {rerank}")
    print(f"  Score threshold  : {score_threshold}")
    print(f"  Raw candidates   : {len(raw_results)}")
    print(f"  Final chunks     : {len(final_chunks)}")
    if filter_stats:
        print(f"  Filter stats     : {filter_stats}")
    print(f"\n  Candidate scores (pre-filter):")
    for i, (doc, score) in enumerate(raw_results[:20], 1):
        src = doc.metadata.get("source", "unknown")
        norm = _normalize_score(score)
        status = "✓" if norm >= score_threshold else "✗"
        print(f"    [{status}] #{i:02d}  score={norm:.4f}  source={src}")
    if len(raw_results) > 20:
        print(f"    ... and {len(raw_results) - 20} more")
    print(f"\n  Accepted chunks:")
    if final_chunks:
        for i, chunk in enumerate(final_chunks, 1):
            reranked_flag = " [reranked]" if chunk.metadata.get("reranked") else ""
            trimmed_flag  = " [trimmed]"  if chunk.metadata.get("budget_trimmed") else ""
            orig = (
                f"  orig={chunk.metadata['original_score']:.4f}"
                if chunk.metadata.get("reranked") else ""
            )
            print(
                f"    #{i:02d}  score={chunk.score:.4f}{orig}  "
                f"chars={len(chunk.content):,}  "
                f"~{len(chunk.content)//4} tokens  "
                f"source={chunk.source}{reranked_flag}{trimmed_flag}"
            )
    else:
        print("    (none — check score_threshold or ingest more documents)")
    print(sep)


# ---------------------------------------------------------------------------
# ── Public API ────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def retrieve(
    query: str,
    top_k: int | None = None,
    score_threshold: float | None = None,
    debug: bool = False,
    # Enhancement toggles — all optional, default OFF for backward compat
    normalize: bool = True,
    hybrid: bool = False,
    rerank: bool = False,
    # Context filter options
    max_context_tokens: int = DEFAULT_MAX_TOKENS,
    gap_ratio: float | None = None,
    overlap_threshold: float | None = None,
) -> list[RetrievedChunk]:
    """
    Retrieve relevant document chunks from ChromaDB for a given query.

    Processing pipeline
    -------------------
    Layer 1  Query normalisation (normalize=True)
    Layer 2  Semantic search (always) + optional BM25 hybrid fusion
    Layer 3  Score normalisation → threshold filter → content cleaning →
             sort descending → fingerprint dedup → top-k slice
    Layer 4  Optional cross-encoder re-ranking
    Layer 5  Context quality filter:
               • quality_filter     — removes low-information chunks
               • semantic_dedup     — removes near-duplicates by word overlap
               • score_gap_filter   — drops tail chunks far below best score
               • apply_token_budget — trims to token limit for LLM safety

    Args:
        query:               Raw natural-language query.
        top_k:               Candidates after Layer 3. Defaults to config.
        score_threshold:     Minimum relevance score [0,1]. Defaults to config.
        debug:               Print detailed pipeline report to stdout.
        normalize:           Apply query normalisation (default True).
        hybrid:              BM25 + semantic fusion via RRF (default False).
        rerank:              Cross-encoder re-ranking (default False).
        max_context_tokens:  Token budget for Layer 5 (default 6,000).
        gap_ratio:           Score gap ratio for tail filtering (default 0.55).
        overlap_threshold:   Word overlap ratio for semantic dedup (default 0.70).

    Returns:
        List of :class:`RetrievedChunk` sorted by relevance descending,
        quality-filtered and token-capped. Empty list if nothing qualifies.
    """
    effective_top_k: int = top_k if top_k is not None else settings.retrieval_top_k
    effective_threshold: float = (
        score_threshold
        if score_threshold is not None
        else settings.retrieval_score_threshold
    )

    # ── Layer 1: Query normalisation ──────────────────────────────────────
    original_query = query
    retrieval_query = normalize_query(query) if normalize else query

    # Over-fetch to give dedup / filtering headroom
    fetch_k = max(effective_top_k * 3, effective_top_k + 10)

    # ── Layer 2a: Semantic search (always runs) ───────────────────────────
    semantic_results = _semantic_search(retrieval_query, fetch_k)

    # ── Layer 2b: Hybrid fusion (optional) ───────────────────────────────
    if hybrid:
        keyword_results = _bm25_search(retrieval_query, fetch_k)
        if keyword_results:
            raw_results = _reciprocal_rank_fusion(semantic_results, keyword_results)
        else:
            raw_results = semantic_results
    else:
        raw_results = semantic_results

    # ── Layer 3: Score normalisation + threshold filter + clean ──────────
    candidates: list[RetrievedChunk] = []
    for doc, raw_score in raw_results:
        score = _normalize_score(raw_score)
        if score < effective_threshold:
            continue
        cleaned = _clean_content(doc.page_content)
        if not _is_meaningful(cleaned):
            continue
        candidates.append(
            RetrievedChunk(
                content=cleaned,
                source=doc.metadata.get("source", "unknown"),
                score=round(score, 4),
                metadata=doc.metadata,
            )
        )

    # Sort descending, fingerprint-dedup, apply top-k
    candidates.sort(key=lambda c: c.score, reverse=True)
    candidates = _deduplicate(candidates)
    candidates = candidates[:effective_top_k]

    # ── Layer 4: Re-ranking (optional) ────────────────────────────────────
    if rerank and candidates:
        candidates = _rerank(original_query, candidates, effective_top_k)

    # ── Layer 5: Context quality filter ───────────────────────────────────
    # Applied after re-ranking so it operates on the final ordered list.
    filter_kwargs: dict = {"max_tokens": max_context_tokens, "debug": debug}
    if gap_ratio is not None:
        filter_kwargs["gap_ratio"] = gap_ratio
    if overlap_threshold is not None:
        filter_kwargs["overlap_threshold"] = overlap_threshold

    candidates, filter_stats = filter_chunks(candidates, **filter_kwargs)

    if debug:
        _debug_log(
            original_query=original_query,
            normalised_query=retrieval_query,
            raw_results=raw_results,
            final_chunks=candidates,
            score_threshold=effective_threshold,
            hybrid=hybrid,
            rerank=rerank,
            filter_stats=str(filter_stats),
        )

    return candidates


def format_context(chunks: list[RetrievedChunk]) -> str:
    """
    Render retrieved chunks as a structured, LLM-ready context string.

    Format::

        [Source: <file> | Score: <0.00>]
        Content: <text>

        ---

        [Source: <file> | Score: <0.00>]
        Content: <text>

    The total output is capped at MAX_CONTEXT_CHARS (10,000 chars).
    Chunks are ordered by score descending so the most relevant content
    is always included even when the cap truncates later chunks.

    Returns:
        Formatted string, or FALLBACK_MESSAGE when chunks is empty.
    """
    if not chunks:
        return FALLBACK_MESSAGE

    parts: list[str] = []
    total_chars = 0

    for chunk in chunks:
        header = f"[Source: {chunk.source} | Score: {chunk.score:.2f}]"
        body = f"Content: {chunk.content}"
        block = f"{header}\n{body}"
        block_len = len(block)

        if total_chars + block_len > MAX_CONTEXT_CHARS:
            remaining = (
                MAX_CONTEXT_CHARS
                - total_chars
                - len(header)
                - len("\nContent: ")
                - 3  # for "..."
            )
            if remaining > MIN_CONTENT_CHARS:
                parts.append(f"{header}\nContent: {chunk.content[:remaining]}...")
            break

        parts.append(block)
        total_chars += block_len

    return "\n\n---\n\n".join(parts)
