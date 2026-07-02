"""
Context quality filtering for the Valura QA Copilot RAG pipeline.

Sits between raw retrieval and LLM prompt assembly.
Ensures only high-signal, non-redundant, token-safe chunks reach the LLM.

Pipeline (applied in order):
  1. quality_filter    — drops low-information chunks
  2. semantic_dedup    — removes near-duplicates by content overlap
  3. score_gap_filter  — drops chunks that fall too far below the best score
  4. token_budget      — trims and caps to fit within the LLM context window
  5. per_chunk_trim    — truncates individual oversized chunks before assembly

All functions are pure — they take and return list[RetrievedChunk] so
they can be composed freely and tested in isolation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.retrieval.models import RetrievedChunk


# ---------------------------------------------------------------------------
# Tuneable constants
# ---------------------------------------------------------------------------

# Characters per token — GPT-4 / Gemini average ~4 chars/token for English
_CHARS_PER_TOKEN: float = 4.0

# Hard token ceiling for context passed to the LLM.
# Gemini 1.5 Pro supports 1M tokens; GPT-4o supports 128k.
# We use a conservative 6,000-token budget so memory + system prompt
# + RAG context fit comfortably inside a 8k-token call.
DEFAULT_MAX_TOKENS: int = 6_000

# If a chunk scores less than (best_score * this ratio), treat it as noise.
# Example: best=0.90, ratio=0.55 → drop anything below 0.495
SCORE_GAP_RATIO: float = 0.55

# Maximum characters for a single chunk before it gets trimmed.
# Keeps one verbose chunk from dominating the entire context window.
MAX_CHUNK_CHARS: int = 1_200

# Minimum word overlap ratio to consider two chunks near-duplicates.
# 0.70 means 70%+ of the shorter chunk's words appear in the longer one.
OVERLAP_THRESHOLD: float = 0.70

# Minimum distinct word count to consider a chunk informative.
MIN_DISTINCT_WORDS: int = 8

# Penalty multipliers for low-quality signals
_BULLET_RATIO_LIMIT: float = 0.60   # >60% lines starting with bullet = noise
_DIGIT_RATIO_LIMIT:  float = 0.70   # >70% of content is digits/symbols = noise


# ---------------------------------------------------------------------------
# Helper: token estimation
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Estimate token count using the chars-per-token heuristic."""
    return max(1, int(len(text) / _CHARS_PER_TOKEN))


# ---------------------------------------------------------------------------
# Step 1: Quality filter
# ---------------------------------------------------------------------------

def quality_filter(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """
    Drop chunks that are informationally poor:

    - Too few distinct words  (headers, captions, single sentences)
    - Predominantly bullet symbols with no prose
    - Predominantly digits/punctuation  (tables, code without context)

    This is stricter than _is_meaningful() in retriever.py which only
    checks character count and presence of letters.
    """
    good: list[RetrievedChunk] = []
    for chunk in chunks:
        text = chunk.content.strip()
        words = re.findall(r"[A-Za-z]{2,}", text)

        # Must have enough distinct real words
        if len(set(words)) < MIN_DISTINCT_WORDS:
            continue

        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if lines:
            # Reject if most lines are just bullet points with no content
            bullet_lines = sum(
                1 for l in lines
                if re.match(r"^[\-\*\•\·\►\▸\▷\→\⁃]+\s*$", l)
            )
            if len(lines) > 2 and bullet_lines / len(lines) > _BULLET_RATIO_LIMIT:
                continue

        # Reject if content is mostly non-alphabetic
        alpha_chars = sum(1 for c in text if c.isalpha())
        if len(text) > 0 and alpha_chars / len(text) < (1 - _DIGIT_RATIO_LIMIT):
            continue

        good.append(chunk)

    return good


# ---------------------------------------------------------------------------
# Step 2: Semantic deduplication
# ---------------------------------------------------------------------------

def _word_set(text: str) -> set[str]:
    """Extract lowercase content words (length ≥ 3) from text."""
    return {w.lower() for w in re.findall(r"[A-Za-z]{3,}", text)}


def semantic_dedup(
    chunks: list[RetrievedChunk],
    overlap_threshold: float = OVERLAP_THRESHOLD,
) -> list[RetrievedChunk]:
    """
    Remove near-duplicate chunks using word-overlap similarity.

    Two chunks are considered duplicates when the Jaccard-like overlap
    between their word sets exceeds `overlap_threshold`.

    Specifically:
        overlap = |words(A) ∩ words(B)| / |words(shorter chunk)|

    We use the shorter chunk as the denominator so a short chunk that is
    fully contained within a longer one gets correctly identified as a
    duplicate — while two unrelated long chunks with incidentally shared
    vocabulary do not.

    Chunks are assumed to be pre-sorted by score descending.
    The higher-scoring copy is always kept.
    """
    accepted: list[RetrievedChunk] = []
    accepted_word_sets: list[set[str]] = []

    for chunk in chunks:
        chunk_words = _word_set(chunk.content)
        if not chunk_words:
            continue

        is_dup = False
        for existing_words in accepted_word_sets:
            shorter_len = min(len(chunk_words), len(existing_words))
            if shorter_len == 0:
                continue
            intersection = len(chunk_words & existing_words)
            if intersection / shorter_len >= overlap_threshold:
                is_dup = True
                break

        if not is_dup:
            accepted.append(chunk)
            accepted_word_sets.append(chunk_words)

    return accepted


# ---------------------------------------------------------------------------
# Step 3: Score gap filter
# ---------------------------------------------------------------------------

def score_gap_filter(
    chunks: list[RetrievedChunk],
    gap_ratio: float = SCORE_GAP_RATIO,
) -> list[RetrievedChunk]:
    """
    Drop chunks whose relevance score falls too far below the best result.

    If the top chunk scores 0.90 and gap_ratio is 0.55, any chunk below
    0.90 × 0.55 = 0.495 is considered noise relative to the best match.

    This prevents a situation where a high-confidence top chunk is
    diluted by barely-relevant tail chunks.

    Skipped when only one chunk exists (nothing to compare against).
    """
    if len(chunks) <= 1:
        return chunks

    best_score = chunks[0].score  # assumes pre-sorted descending
    threshold  = best_score * gap_ratio

    return [c for c in chunks if c.score >= threshold]


# ---------------------------------------------------------------------------
# Step 4 + 5: Token budget enforcement + per-chunk trimming
# ---------------------------------------------------------------------------

def apply_token_budget(
    chunks: list[RetrievedChunk],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_chunk_chars: int = MAX_CHUNK_CHARS,
) -> list[RetrievedChunk]:
    """
    Trim individual chunks and enforce a total token ceiling.

    Steps
    -----
    1. Trim each chunk's content to `max_chunk_chars` so no single chunk
       dominates the context window. A truncation notice is appended.
    2. Accumulate chunks into the result until adding the next one would
       exceed `max_tokens`. The most relevant chunks (highest score) are
       always included first since the list is score-sorted.

    Args:
        chunks:          Score-sorted list of RetrievedChunk.
        max_tokens:      Total token budget for all context.
        max_chunk_chars: Per-chunk character ceiling before token counting.

    Returns:
        Subset of chunks that fits within the token budget, each with
        content trimmed to max_chunk_chars.
    """
    result: list[RetrievedChunk] = []
    used_tokens = 0

    for chunk in chunks:
        # Per-chunk trim
        content = chunk.content
        if len(content) > max_chunk_chars:
            content = content[:max_chunk_chars].rstrip() + "… [trimmed]"

        chunk_tokens = estimate_tokens(content)

        # Stop adding chunks once we'd exceed the budget
        if used_tokens + chunk_tokens > max_tokens:
            # Try to fit a trimmed version if meaningful content remains
            remaining_tokens = max_tokens - used_tokens
            remaining_chars  = int(remaining_tokens * _CHARS_PER_TOKEN) - 20
            if remaining_chars > 100:
                trimmed_content = content[:remaining_chars].rstrip() + "… [budget trimmed]"
                result.append(RetrievedChunk(
                    content=trimmed_content,
                    source=chunk.source,
                    score=chunk.score,
                    metadata={**chunk.metadata, "budget_trimmed": True},
                ))
            break

        result.append(RetrievedChunk(
            content=content,
            source=chunk.source,
            score=chunk.score,
            metadata=chunk.metadata,
        ))
        used_tokens += chunk_tokens

    return result


# ---------------------------------------------------------------------------
# Public: combined pipeline
# ---------------------------------------------------------------------------

@dataclass
class FilterStats:
    """Diagnostic information from the filter pipeline."""
    input_count:        int
    after_quality:      int
    after_semantic_dedup: int
    after_score_gap:    int
    after_token_budget: int
    total_tokens_used:  int

    def __str__(self) -> str:
        return (
            f"Filter pipeline: "
            f"{self.input_count} in → "
            f"{self.after_quality} quality → "
            f"{self.after_semantic_dedup} dedup → "
            f"{self.after_score_gap} score-gap → "
            f"{self.after_token_budget} final "
            f"({self.total_tokens_used} tokens)"
        )


def filter_chunks(
    chunks: list[RetrievedChunk],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_chunk_chars: int = MAX_CHUNK_CHARS,
    gap_ratio: float = SCORE_GAP_RATIO,
    overlap_threshold: float = OVERLAP_THRESHOLD,
    debug: bool = False,
) -> tuple[list[RetrievedChunk], FilterStats]:
    """
    Run the full context quality filter pipeline.

    Steps (in order):
      1. quality_filter       — remove low-information chunks
      2. semantic_dedup       — remove near-duplicate chunks
      3. score_gap_filter     — remove tail chunks far below the best
      4. apply_token_budget   — trim and cap to token limit

    Args:
        chunks:            Score-sorted list from retrieve().
        max_tokens:        Total LLM context token budget.
        max_chunk_chars:   Per-chunk character ceiling.
        gap_ratio:         Score gap ratio for tail filtering.
        overlap_threshold: Word overlap ratio for semantic dedup.
        debug:             Log filter stats via the module logger.

    Returns:
        (filtered_chunks, FilterStats)
    """
    n_input = len(chunks)

    after_quality = quality_filter(chunks)
    n_quality = len(after_quality)

    after_dedup = semantic_dedup(after_quality, overlap_threshold)
    n_dedup = len(after_dedup)

    after_gap = score_gap_filter(after_dedup, gap_ratio)
    n_gap = len(after_gap)

    final = apply_token_budget(after_gap, max_tokens, max_chunk_chars)
    n_final = len(final)

    total_tokens = sum(estimate_tokens(c.content) for c in final)

    stats = FilterStats(
        input_count          = n_input,
        after_quality        = n_quality,
        after_semantic_dedup = n_dedup,
        after_score_gap      = n_gap,
        after_token_budget   = n_final,
        total_tokens_used    = total_tokens,
    )

    if debug:
        logger.debug(str(stats))

    return final, stats


import logging
logger = logging.getLogger(__name__)
