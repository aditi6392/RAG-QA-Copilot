"""
Valura QA Copilot — prompt message builders.

Each builder assembles the exact [system, user] message list consumed by the
LLM client.  The system message is ALWAYS the SYSTEM_CONTROLLER — it enforces
strict template compliance and anti-hallucination rules on every call.

Public functions
----------------
build_rag_messages(question, context)             → RAG Q&A answer
build_chat_messages(question)                     → Context-free QA answer
build_test_case_messages(feature, context)        → Test case generation
build_bug_report_messages(description, context)   → Bug report generation
build_test_scenario_messages(feature, context)    → Test scenario analysis
build_clickup_task_messages(request, context)     → ClickUp task export
"""
from __future__ import annotations

from typing import Literal

from app.prompts.templates import (
    SYSTEM_CONTROLLER,
    TEST_CASE_TEMPLATE,
    BUG_REPORT_TEMPLATE,
    TEST_SCENARIO_TEMPLATE,
    RAG_ANSWER_TEMPLATE,
    RAG_CHAT_FALLBACK_TEMPLATE,
    CLICKUP_TASK_TEMPLATE,
)

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

MessageRole = Literal["system", "user", "assistant"]
Message = dict[str, str]  # {"role": "system"|"user"|"assistant", "content": "..."}

_INSUFFICIENT_CONTEXT = "Insufficient context available in knowledge base."


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _messages(user_content: str) -> list[Message]:
    """Wrap user content with the locked system controller prompt."""
    return [
        {"role": "system", "content": SYSTEM_CONTROLLER},
        {"role": "user",   "content": user_content},
    ]


def _safe_context(context: str) -> str:
    """
    Guarantee the context slot is never empty.
    An empty context string causes the LLM to hallucinate rather than
    admitting knowledge gaps — this makes the gap explicit.
    """
    return context.strip() if context and context.strip() else _INSUFFICIENT_CONTEXT


# ---------------------------------------------------------------------------
# Builder 1 — RAG Q&A answer
# ---------------------------------------------------------------------------

def build_rag_messages(question: str, context: str) -> list[Message]:
    """
    Build the message list for a RAG-grounded Q&A turn.

    Uses Template 4 (RAG Answer) with the retrieved context block injected
    twice — once in the header for visibility and once in the answer section.
    """
    safe_ctx = _safe_context(context)
    user_content = RAG_ANSWER_TEMPLATE.format(
        context=safe_ctx,
        question=question,
    )
    return _messages(user_content)


# ---------------------------------------------------------------------------
# Builder 2 — Context-free chat fallback
# ---------------------------------------------------------------------------

def build_chat_messages(question: str) -> list[Message]:
    """
    Build the message list for a QA question with no retrieved context.

    The LLM is instructed to label all content as [GENERAL KNOWLEDGE] so
    the caller can distinguish grounded answers from inferred ones.
    """
    user_content = RAG_CHAT_FALLBACK_TEMPLATE.format(question=question)
    return _messages(user_content)


# ---------------------------------------------------------------------------
# Builder 3 — Test case generation  (Template 1)
# ---------------------------------------------------------------------------

def build_test_case_messages(feature: str, context: str) -> list[Message]:
    """
    Build the message list for ClickUp-standard test case generation.

    The system controller enforces:
      - numbered steps
      - Priority: High / Medium / Low
      - Type: Functional / UI / API / Security / Performance / Data
      - no fields skipped
    """
    user_content = TEST_CASE_TEMPLATE.format(
        context=_safe_context(context),
        feature=feature,
    )
    return _messages(user_content)


# ---------------------------------------------------------------------------
# Builder 4 — Bug report generation  (Template 2)
# ---------------------------------------------------------------------------

def build_bug_report_messages(description: str, context: str) -> list[Message]:
    """
    Build the message list for ClickUp/Jira-standard bug report generation.

    The system controller enforces:
      - Severity: Critical / High / Medium / Low
      - Priority aligned to Severity
      - Issue Type from the locked enum
    """
    user_content = BUG_REPORT_TEMPLATE.format(
        context=_safe_context(context),
        description=description,
    )
    return _messages(user_content)


# ---------------------------------------------------------------------------
# Builder 5 — Test scenario analysis  (Template 3)
# ---------------------------------------------------------------------------

def build_test_scenario_messages(feature: str, context: str) -> list[Message]:
    """
    Build the message list for test scenario generation.

    The system controller enforces all four mandatory categories:
      Positive Scenarios / Negative Scenarios / Edge Cases / Boundary Conditions
    """
    user_content = TEST_SCENARIO_TEMPLATE.format(
        context=_safe_context(context),
        feature=feature,
    )
    return _messages(user_content)


# ---------------------------------------------------------------------------
# Builder 6 — ClickUp task export  (Template 5)
# ---------------------------------------------------------------------------

def build_clickup_task_messages(request: str, context: str) -> list[Message]:
    """
    Build the message list for ClickUp task export format.

    Produces a single task block with:
      Task Title / Description / Steps / Expected Result / Actual Result /
      Issue Type / Priority / Tags
    """
    user_content = CLICKUP_TASK_TEMPLATE.format(
        context=_safe_context(context),
        request=request,
    )
    return _messages(user_content)


# ---------------------------------------------------------------------------
# Builder 7 — RAG Q&A with conversation history  (memory-aware)
# ---------------------------------------------------------------------------

def build_rag_messages_with_history(
    question: str,
    context: str,
    history: list[Message],
) -> list[Message]:
    """
    Build the full message list for a memory-aware RAG turn.

    Final message order sent to the LLM:

        [0]  system   → SYSTEM_CONTROLLER   (identity + strict rules)
        [1…N] user/assistant → conversation history (last N turns)
        [-1]  user    → RAG_ANSWER_TEMPLATE (fresh context + current question)

    Why this order matters
    ----------------------
    - The system prompt anchors identity and anti-hallucination rules.
    - History gives the model conversational continuity (follow-ups work).
    - The RAG user turn comes LAST so the model's attention is on the
      current question and its freshly retrieved context — not on stale
      history content.

    Memory rule
    -----------
    History is for FLOW only. RAG retrieval always runs fresh on the
    current query — history never replaces or bypasses knowledge retrieval.

    Args:
        question:  The current user question (raw, not prompt-wrapped).
        context:   Formatted RAG context from format_context().
        history:   List of {"role", "content"} dicts from session memory.
                   Pass [] for a fresh session — degrades to standard RAG.
    """
    # Current RAG turn — same template as the standard builder
    safe_ctx = _safe_context(context)
    user_content = RAG_ANSWER_TEMPLATE.format(
        context=safe_ctx,
        question=question,
    )

    return [
        {"role": "system", "content": SYSTEM_CONTROLLER},
        *history,                              # ← injected conversation history
        {"role": "user",   "content": user_content},
    ]
