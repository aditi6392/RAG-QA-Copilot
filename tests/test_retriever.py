"""
TC-RET-* — Retrieval pipeline unit tests.

Covers:
  TC-RET-01  Query normalisation — stopword removal
  TC-RET-02  Query normalisation — punctuation stripping
  TC-RET-03  Query normalisation — preserves hyphenated QA terms
  TC-RET-04  Query normalisation — empty-after-stripping fallback
  TC-RET-05  Score normalisation — clamps values above 1.0
  TC-RET-06  Score normalisation — clamps negative values
  TC-RET-07  Content cleaner — collapses excessive blank lines
  TC-RET-08  Content cleaner — strips inline whitespace
  TC-RET-09  Meaningfulness filter — rejects short/noise chunks
  TC-RET-10  Meaningfulness filter — accepts substantive text
  TC-RET-11  Deduplication — removes chunks with identical fingerprint
  TC-RET-12  Deduplication — retains unique chunks
  TC-RET-13  format_context — empty list returns FALLBACK_MESSAGE
  TC-RET-14  format_context — output contains source and score header
  TC-RET-15  format_context — output respects MAX_CONTEXT_CHARS
  TC-RET-16  format_context — chunks sorted highest score first
  TC-RET-17  retrieve() — filters chunks below score_threshold
  TC-RET-18  retrieve() — sorts results by score descending
  TC-RET-19  retrieve() — deduplicates identical content
  TC-RET-20  retrieve() — respects top_k limit
  TC-RET-21  RRF fusion — higher dual-list rank wins over single-list rank
"""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document

from app.retrieval.retriever import (
    RetrievedChunk,
    normalize_query,
    _clean_content,
    _is_meaningful,
    _deduplicate,
    _normalize_score,
    _reciprocal_rank_fusion,
    format_context,
    retrieve,
    FALLBACK_MESSAGE,
    MAX_CONTEXT_CHARS,
)


# ===========================================================================
# TC-RET-01 … TC-RET-04  Query normalisation
# ===========================================================================

class TestNormalizeQuery:

    def test_removes_stopwords(self):
        """TC-RET-01: Common English stopwords are stripped from query."""
        result = normalize_query("What are the Test Cases for Login?")
        assert "what" not in result
        assert "are" not in result
        assert "the" not in result
        assert "for" not in result
        assert "test" in result
        assert "cases" in result
        assert "login" in result

    def test_strips_punctuation(self):
        """TC-RET-02: Punctuation is removed from query tokens."""
        result = normalize_query("How do I reproduce the NULL pointer bug?")
        assert "?" not in result
        assert "reproduce" in result
        assert "null" in result
        assert "pointer" in result
        assert "bug" in result

    def test_preserves_hyphenated_terms(self):
        """TC-RET-03: Hyphens inside QA terms like 'end-to-end' are kept."""
        result = normalize_query("end-to-end test cases")
        assert "end-to-end" in result

    def test_all_stopwords_fallback(self):
        """TC-RET-04: If all tokens are stopwords, returns lowercased original."""
        result = normalize_query("What is the a")
        # Should not be empty — falls back to lowercase original
        assert len(result) > 0

    def test_lowercases_output(self):
        result = normalize_query("UPPERCASE QUERY LOGIN")
        assert result == result.lower()


# ===========================================================================
# TC-RET-05 … TC-RET-06  Score normalisation
# ===========================================================================

class TestNormalizeScore:

    def test_clamps_above_one(self):
        """TC-RET-05: Scores above 1.0 (e.g. from l2 metric) are clamped to 1.0."""
        assert _normalize_score(1.5) == 1.0

    def test_clamps_negative(self):
        """TC-RET-06: Negative scores are clamped to 0.0."""
        assert _normalize_score(-0.3) == 0.0

    def test_passthrough_valid_range(self):
        assert _normalize_score(0.75) == pytest.approx(0.75)

    def test_boundary_zero(self):
        assert _normalize_score(0.0) == 0.0

    def test_boundary_one(self):
        assert _normalize_score(1.0) == 1.0


# ===========================================================================
# TC-RET-07 … TC-RET-08  Content cleaner
# ===========================================================================

class TestCleanContent:

    def test_collapses_excessive_blank_lines(self):
        """TC-RET-07: Three or more consecutive newlines collapse to two."""
        text = "paragraph one\n\n\n\n\nparagraph two"
        result = _clean_content(text)
        assert "\n\n\n" not in result
        assert "paragraph one" in result
        assert "paragraph two" in result

    def test_strips_inline_whitespace(self):
        """TC-RET-08: Multiple spaces within a line collapse to one."""
        text = "word1   word2\t\tword3"
        result = _clean_content(text)
        assert "  " not in result
        assert "word1 word2 word3" in result

    def test_normalises_crlf(self):
        text = "line1\r\nline2\rline3"
        result = _clean_content(text)
        assert "\r" not in result


# ===========================================================================
# TC-RET-09 … TC-RET-10  Meaningfulness filter
# ===========================================================================

class TestIsMeaningful:

    def test_rejects_page_number_noise(self):
        """TC-RET-09: Short noise strings like page numbers are rejected."""
        assert _is_meaningful("— 42 —") is False

    def test_rejects_empty_string(self):
        assert _is_meaningful("") is False

    def test_rejects_only_punctuation(self):
        assert _is_meaningful("... --- ===") is False

    def test_rejects_below_min_chars(self):
        assert _is_meaningful("ok") is False

    def test_accepts_substantive_text(self):
        """TC-RET-10: A paragraph with real words passes the filter."""
        assert _is_meaningful(
            "The login module authenticates users via email and password."
        ) is True

    def test_accepts_multiline_content(self):
        text = "Line one contains information.\nLine two contains more details about the feature."
        assert _is_meaningful(text) is True


# ===========================================================================
# TC-RET-11 … TC-RET-12  Deduplication
# ===========================================================================

class TestDeduplicate:

    def test_removes_identical_fingerprint(self, sip_chunk, duplicate_chunk):
        """TC-RET-11: Chunks sharing the same opening 200-char fingerprint are deduplicated."""
        # sip_chunk and duplicate_chunk share the same first 200 chars
        chunks = [sip_chunk, duplicate_chunk]
        result = _deduplicate(chunks)
        assert len(result) == 1
        # The first one in the list is kept
        assert result[0].source == sip_chunk.source

    def test_retains_unique_chunks(self, sip_chunk, login_chunk, mutual_fund_chunk):
        """TC-RET-12: Chunks with different content are all kept."""
        chunks = [sip_chunk, login_chunk, mutual_fund_chunk]
        result = _deduplicate(chunks)
        assert len(result) == 3

    def test_empty_list(self):
        assert _deduplicate([]) == []


# ===========================================================================
# TC-RET-13 … TC-RET-16  format_context
# ===========================================================================

class TestFormatContext:

    def test_empty_returns_fallback(self):
        """TC-RET-13: Empty chunk list returns the canonical fallback message."""
        result = format_context([])
        assert result == FALLBACK_MESSAGE

    def test_header_format(self, sip_chunk):
        """TC-RET-14: Each chunk includes [Source: X | Score: Y] header."""
        result = format_context([sip_chunk])
        assert "[Source: valura_sip_guide.pdf | Score: 0.91]" in result
        assert "Content:" in result

    def test_respects_max_context_chars(self):
        """TC-RET-15: Total output never exceeds MAX_CONTEXT_CHARS."""
        big_chunks = [
            RetrievedChunk(
                content="A" * 3000,
                source=f"doc_{i}.pdf",
                score=round(0.9 - i * 0.01, 2),
            )
            for i in range(10)
        ]
        result = format_context(big_chunks)
        assert len(result) <= MAX_CONTEXT_CHARS + 200  # small buffer for headers

    def test_highest_score_chunk_appears_first(self, multi_chunks):
        """TC-RET-16: Chunks are rendered in score-descending order."""
        # sip_chunk has score 0.91 — should appear before mutual_fund (0.85)
        result = format_context(multi_chunks)
        sip_pos = result.find("valura_sip_guide.pdf")
        mf_pos = result.find("valura_mutual_funds.pdf")
        assert sip_pos < mf_pos

    def test_separator_between_chunks(self, sip_chunk, login_chunk):
        result = format_context([sip_chunk, login_chunk])
        assert "---" in result


# ===========================================================================
# TC-RET-17 … TC-RET-20  retrieve() integration
# ===========================================================================

class TestRetrieve:

    def _make_doc(self, content: str, source: str = "test.pdf") -> Document:
        return Document(page_content=content, metadata={"source": source})

    def test_filters_below_score_threshold(self, mock_vector_store):
        """TC-RET-17: Chunks scoring below score_threshold are excluded."""
        mock_vector_store.similarity_search_with_relevance_scores.return_value = [
            (self._make_doc("High relevance content about login authentication flow."), 0.90),
            (self._make_doc("Barely related content that should be dropped entirely."), 0.10),
        ]
        results = retrieve("login", score_threshold=0.5, normalize=False)
        assert len(results) == 1
        assert "login authentication" in results[0].content

    def test_sorts_by_score_descending(self, mock_vector_store):
        """TC-RET-18: Results are always ordered highest score first."""
        mock_vector_store.similarity_search_with_relevance_scores.return_value = [
            (self._make_doc("Medium relevance content about the payment module."), 0.70),
            (self._make_doc("High relevance content about the authentication system."), 0.95),
            (self._make_doc("Low relevance content about something unrelated here."), 0.55),
        ]
        results = retrieve("authentication", score_threshold=0.3, normalize=False)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_deduplicates_identical_content(self, mock_vector_store):
        """TC-RET-19: Identical chunks retrieved from two sources are deduplicated."""
        content = "SIP in Valura allows periodic investment in mutual funds on schedule."
        mock_vector_store.similarity_search_with_relevance_scores.return_value = [
            (self._make_doc(content, source="doc_a.pdf"), 0.88),
            (self._make_doc(content, source="doc_b.pdf"), 0.87),
        ]
        results = retrieve("SIP investment", score_threshold=0.3, normalize=False)
        assert len(results) == 1

    def test_respects_top_k(self, mock_vector_store):
        """TC-RET-20: Returns at most top_k chunks even when more pass the threshold."""
        mock_vector_store.similarity_search_with_relevance_scores.return_value = [
            (self._make_doc(f"Unique content about feature {i} in the system."), 0.8)
            for i in range(20)
        ]
        results = retrieve("feature", top_k=3, score_threshold=0.3, normalize=False)
        assert len(results) <= 3

    def test_returns_empty_when_nothing_passes_threshold(self, mock_vector_store):
        mock_vector_store.similarity_search_with_relevance_scores.return_value = [
            (self._make_doc("Unrelated content about quantum physics experiments."), 0.05),
        ]
        results = retrieve("quantum computing", score_threshold=0.5, normalize=False)
        assert results == []

    def test_fallback_message_on_empty_retrieve(self, mock_vector_store):
        """format_context on empty retrieve returns the Valura fallback message."""
        mock_vector_store.similarity_search_with_relevance_scores.return_value = []
        results = retrieve("quantum computing", normalize=False)
        context = format_context(results)
        assert context == FALLBACK_MESSAGE

    def test_noise_chunks_filtered(self, mock_vector_store):
        """_is_meaningful rejects pure noise content even with high score."""
        mock_vector_store.similarity_search_with_relevance_scores.return_value = [
            (self._make_doc("— 42 —"), 0.95),  # page number noise
            (self._make_doc("ab"), 0.92),       # too short
        ]
        results = retrieve("anything", score_threshold=0.3, normalize=False)
        assert results == []


# ===========================================================================
# TC-RET-21  RRF fusion
# ===========================================================================

class TestRRFFusion:

    def _make_doc(self, text: str) -> Document:
        return Document(page_content=text, metadata={"source": "rrf_test.pdf"})

    def test_document_in_both_lists_outranks_single_list(self):
        """TC-RET-21: A doc appearing in both semantic and keyword lists scores higher via RRF."""
        shared_content = "SIP investment plan in Valura mutual fund system."
        unique_content = "Unrelated content about something else entirely here."

        shared_doc = self._make_doc(shared_content)
        unique_doc = self._make_doc(unique_content)

        semantic = [(shared_doc, 0.80), (unique_doc, 0.75)]
        keyword  = [(shared_doc, 0.90)]

        fused = _reciprocal_rank_fusion(semantic, keyword)
        contents = [doc.page_content for doc, _ in fused]

        assert contents[0] == shared_content, (
            "Document appearing in both lists should rank first after RRF fusion"
        )

    def test_rrf_scores_normalised_to_unit_range(self):
        """RRF output scores must be in (0, 1]."""
        docs = [self._make_doc(f"Content {i} about system feature module.") for i in range(5)]
        semantic = [(d, 0.9 - i * 0.05) for i, d in enumerate(docs)]
        keyword  = [(d, 0.8 - i * 0.05) for i, d in enumerate(docs[:3])]

        fused = _reciprocal_rank_fusion(semantic, keyword)
        for _, score in fused:
            assert 0.0 < score <= 1.0, f"RRF score {score} out of (0, 1] range"

    def test_empty_keyword_returns_semantic_order(self):
        """When keyword list is empty, fused order matches semantic order."""
        docs = [self._make_doc(f"Document {i} with enough text to be meaningful.") for i in range(3)]
        semantic = [(d, 0.9 - i * 0.1) for i, d in enumerate(docs)]

        fused = _reciprocal_rank_fusion(semantic, [])
        fused_contents = [doc.page_content for doc, _ in fused]
        semantic_contents = [doc.page_content for doc, _ in semantic]

        assert fused_contents == semantic_contents
