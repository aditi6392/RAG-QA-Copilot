"""
TC-HAL-* — Hallucination control tests.

These tests verify that the system never silently fills knowledge gaps with
invented content. They test the pipeline at the prompt layer — asserting that
the correct anti-hallucination instructions and fallback strings are injected
before any LLM call is made.

Covers:
  TC-HAL-01  Unknown query: format_context returns Valura fallback message
  TC-HAL-02  _safe_context never passes empty string to LLM templates
  TC-HAL-03  System controller contains explicit anti-hallucination rules
  TC-HAL-04  System controller requires [INFERRED] tag for ungrounded claims
  TC-HAL-05  System controller forbids inventing environment/version details
  TC-HAL-06  RAG template with no context explicitly signals insufficiency
  TC-HAL-07  Chat fallback requires [GENERAL KNOWLEDGE] label on all content
  TC-HAL-08  retrieve() empty result → format_context → Valura fallback string
  TC-HAL-09  All generation builders propagate insufficient context warning
  TC-HAL-10  System controller does not instruct LLM to fill gaps silently
"""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from app.retrieval.retriever import format_context, FALLBACK_MESSAGE
from app.prompts.templates import (
    SYSTEM_CONTROLLER,
    RAG_ANSWER_TEMPLATE,
    RAG_CHAT_FALLBACK_TEMPLATE,
)
from app.prompts.builder import (
    _safe_context,
    _INSUFFICIENT_CONTEXT,
    build_rag_messages,
    build_chat_messages,
    build_test_case_messages,
    build_bug_report_messages,
    build_test_scenario_messages,
    build_clickup_task_messages,
)


# ===========================================================================
# TC-HAL-01  Valura fallback message for unknown queries
# ===========================================================================

def test_empty_chunks_produce_valura_fallback():
    """TC-HAL-01: format_context([]) must return the exact Valura fallback string."""
    result = format_context([])
    assert result == FALLBACK_MESSAGE
    assert "Valura knowledge base" in result


def test_fallback_message_is_not_generic():
    """TC-HAL-01: Fallback is Valura-branded, not a generic 'no results' message."""
    assert "Valura" in FALLBACK_MESSAGE


# ===========================================================================
# TC-HAL-02  _safe_context prevents empty context reaching LLM
# ===========================================================================

@pytest.mark.parametrize("empty_input", ["", "  ", "\n\t\n", "\r\n"])
def test_safe_context_blocks_empty_inputs(empty_input):
    """TC-HAL-02: No form of empty/whitespace context reaches the LLM template."""
    result = _safe_context(empty_input)
    assert result == _INSUFFICIENT_CONTEXT
    assert len(result) > 0


def test_safe_context_preserves_real_content():
    ctx = "SIP allows periodic investment in mutual funds."
    assert _safe_context(ctx) == ctx.strip()


# ===========================================================================
# TC-HAL-03 … TC-HAL-05  System controller anti-hallucination clauses
# ===========================================================================

def test_system_controller_contains_anti_hallucination_section():
    """TC-HAL-03: System controller has an explicit anti-hallucination section."""
    assert "ANTI-HALLUCINATION" in SYSTEM_CONTROLLER.upper()


def test_system_controller_requires_inferred_tag():
    """TC-HAL-04: System controller instructs LLM to tag ungrounded claims [INFERRED]."""
    assert "[INFERRED]" in SYSTEM_CONTROLLER


def test_system_controller_forbids_inventing_details():
    """TC-HAL-05: System controller explicitly bans inventing env/version/credentials."""
    lower = SYSTEM_CONTROLLER.lower()
    # At least one of these anti-hallucination guardrails must be present
    assert any(phrase in lower for phrase in [
        "never invent",
        "do not fabricate",
        "traceable to the provided context",
    ])


def test_system_controller_forbids_guessing():
    """System controller should not tell the LLM it's OK to guess."""
    assert "guess" not in SYSTEM_CONTROLLER.lower()


# ===========================================================================
# TC-HAL-06  RAG template signals insufficiency when context is missing
# ===========================================================================

def test_rag_answer_template_with_insufficient_context_contains_warning():
    """TC-HAL-06: When context is the fallback string, the rendered template
    explicitly contains the insufficient context declaration."""
    rendered = RAG_ANSWER_TEMPLATE.format(
        context=_INSUFFICIENT_CONTEXT,
        question="Who built Valura AI?",
    )
    assert _INSUFFICIENT_CONTEXT in rendered


def test_rag_answer_template_contains_insufficiency_instruction():
    """RAG template includes an instruction to state when context is insufficient."""
    assert "insufficient" in RAG_ANSWER_TEMPLATE.lower()


# ===========================================================================
# TC-HAL-07  Chat fallback requires [GENERAL KNOWLEDGE] label
# ===========================================================================

def test_chat_fallback_template_requires_general_knowledge_label():
    """TC-HAL-07: Chat fallback template instructs LLM to label all output
    as [GENERAL KNOWLEDGE] so the user can distinguish grounded from inferred."""
    assert "GENERAL KNOWLEDGE" in RAG_CHAT_FALLBACK_TEMPLATE


# ===========================================================================
# TC-HAL-08  End-to-end: empty retrieve → format_context → Valura fallback
# ===========================================================================

def test_empty_retrieve_pipeline_produces_valura_fallback(mock_vector_store):
    """TC-HAL-08: Full pipeline with no matching documents returns Valura fallback."""
    from app.retrieval.retriever import retrieve

    mock_vector_store.similarity_search_with_relevance_scores.return_value = []
    chunks = retrieve("quantum computing Valura", normalize=False)
    context = format_context(chunks)

    assert context == FALLBACK_MESSAGE
    assert "Valura knowledge base" in context


# ===========================================================================
# TC-HAL-09  All generation builders propagate the fallback string
# ===========================================================================

GENERATION_BUILDERS = [
    ("rag",      lambda: build_rag_messages("Q?", "")),
    ("test_case",lambda: build_test_case_messages("Feature X", "")),
    ("bug",      lambda: build_bug_report_messages("Bug desc", "")),
    ("scenario", lambda: build_test_scenario_messages("Module Y", "")),
    ("clickup",  lambda: build_clickup_task_messages("Create task", "")),
]

@pytest.mark.parametrize("name,builder", GENERATION_BUILDERS)
def test_builder_propagates_insufficient_context(name, builder):
    """TC-HAL-09: Every builder passes the fallback string when context is empty."""
    messages = builder()
    user_content = messages[1]["content"]
    assert _INSUFFICIENT_CONTEXT in user_content, (
        f"Builder '{name}' did not inject insufficient-context fallback "
        f"when context was empty."
    )


# ===========================================================================
# TC-HAL-10  System controller doesn't silently allow gap-filling
# ===========================================================================

def test_system_controller_does_not_permit_silent_gap_filling():
    """TC-HAL-10: System controller must not contain permissive gap-filling phrases."""
    forbidden_phrases = [
        "use your knowledge to fill",
        "infer from your training",
        "make your best guess",
        "assume the answer",
    ]
    lower = SYSTEM_CONTROLLER.lower()
    for phrase in forbidden_phrases:
        assert phrase not in lower, (
            f"System controller contains permissive hallucination phrase: {phrase!r}"
        )
