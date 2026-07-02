"""
Valura QA Copilot — Intent Detection

Classifies a user query into one of five intents and maps it to the
correct prompt builder and output label.

Intents
-------
  TEST_CASE    → TEST_CASE_TEMPLATE      ClickUp-ready test cases
  BUG_REPORT   → BUG_REPORT_TEMPLATE     ClickUp/Jira-ready bug report
  SCENARIO     → TEST_SCENARIO_TEMPLATE  Four-category scenario analysis
  CLICKUP_TASK → CLICKUP_TASK_TEMPLATE   Generic ClickUp task export
  QA_ANSWER    → RAG_ANSWER_TEMPLATE     Standard fact-based RAG answer

Detection strategy
------------------
Rule-based keyword matching against a prioritised pattern list.
Fast, deterministic, zero LLM calls, no external dependencies.
Patterns are compiled once at import time.

Each intent also carries:
  - answer_marker   the output section header to strip when extracting
                    the clean answer from the raw LLM response
  - label           human-readable name shown in API responses / UI
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from app.prompts.builder import (
    Message,
    build_rag_messages_with_history,
    build_test_case_messages,
    build_bug_report_messages,
    build_test_scenario_messages,
    build_clickup_task_messages,
)


# ===========================================================================
# Intent enum
# ===========================================================================

class Intent(str, Enum):
    TEST_CASE    = "test_case"
    BUG_REPORT   = "bug_report"
    SCENARIO     = "scenario"
    CLICKUP_TASK = "clickup_task"
    QA_ANSWER    = "qa_answer"


# ===========================================================================
# Pattern registry
# ===========================================================================
# Each entry: (compiled_pattern, Intent)
# Evaluated top-to-bottom — first match wins.
# Patterns are anchored to whole words to avoid false positives
# (e.g. "scenario" should not match "scenariography").

_PATTERNS: list[tuple[re.Pattern, Intent]] = [
    # ── Bug report ──────────────────────────────────────────────────────
    (re.compile(
        r"\b(bug\s+report|report\s+(a\s+)?bug|create\s+(a\s+)?bug|"
        r"log\s+(a\s+)?bug|file\s+(a\s+)?bug|raise\s+(a\s+)?bug|"
        r"bug\s+description|defect\s+report|issue\s+report|"
        r"crash\s+report|error\s+report)\b",
        re.IGNORECASE,
    ), Intent.BUG_REPORT),

    # ── Test cases ──────────────────────────────────────────────────────
    (re.compile(
        r"\b(test\s+cases?|write\s+tests?|generate\s+tests?|"
        r"create\s+tests?|test\s+plan|test\s+suite|unit\s+tests?|"
        r"functional\s+tests?|regression\s+tests?|smoke\s+tests?|"
        r"e2e\s+tests?|end.to.end\s+tests?|api\s+tests?)\b",
        re.IGNORECASE,
    ), Intent.TEST_CASE),

    # ── Scenarios ───────────────────────────────────────────────────────
    (re.compile(
        r"\b(test\s+scenarios?|scenarios?\s+for|edge\s+cases?|"
        r"boundary\s+(conditions?|values?)|positive\s+(and\s+)?negative|"
        r"negative\s+(and\s+)?positive|what\s+(are\s+the\s+)?scenarios?|"
        r"test\s+coverage|coverage\s+scenarios?)\b",
        re.IGNORECASE,
    ), Intent.SCENARIO),

    # ── ClickUp task ────────────────────────────────────────────────────
    (re.compile(
        r"\b(clickup\s+task|create\s+(a\s+)?task|add\s+(a\s+)?task|"
        r"jira\s+ticket|create\s+(a\s+)?ticket|new\s+ticket|"
        r"export\s+to\s+(clickup|jira)|task\s+format)\b",
        re.IGNORECASE,
    ), Intent.CLICKUP_TASK),
]

# QA_ANSWER is the default — no pattern needed


# ===========================================================================
# Intent result
# ===========================================================================

@dataclass(frozen=True)
class IntentResult:
    intent:        Intent
    label:         str          # human-readable name
    answer_marker: str          # strip everything before this in LLM output
    confidence:    str          # "keyword_match" or "default"


_INTENT_META: dict[Intent, tuple[str, str]] = {
    #                          label                answer_marker
    Intent.TEST_CASE:    ("Test Case Generation",   "────"),
    Intent.BUG_REPORT:   ("Bug Report Generation",  "────"),
    Intent.SCENARIO:     ("Test Scenario Analysis", "────"),
    Intent.CLICKUP_TASK: ("ClickUp Task Export",    "────"),
    Intent.QA_ANSWER:    ("QA Answer",              "Answer:"),
}


# ===========================================================================
# Public: detect_intent
# ===========================================================================

def detect_intent(query: str) -> IntentResult:
    """
    Classify a user query into one of the five QA Copilot intents.

    Evaluation is rule-based:
      1. Evaluate patterns top-to-bottom (bug_report before test_case
         to handle "create a bug report with test cases").
      2. First match wins.
      3. No match → QA_ANSWER (default).

    Args:
        query: Raw user input string.

    Returns:
        :class:`IntentResult` with intent, label, answer_marker, confidence.

    Examples:
        >>> detect_intent("write test cases for login")
        IntentResult(intent=<Intent.TEST_CASE>, ...)

        >>> detect_intent("create a bug report for the crash")
        IntentResult(intent=<Intent.BUG_REPORT>, ...)

        >>> detect_intent("what are the edge cases for payment?")
        IntentResult(intent=<Intent.SCENARIO>, ...)

        >>> detect_intent("what is SIP in Valura?")
        IntentResult(intent=<Intent.QA_ANSWER>, ...)
    """
    for pattern, intent in _PATTERNS:
        if pattern.search(query):
            label, marker = _INTENT_META[intent]
            return IntentResult(
                intent=intent,
                label=label,
                answer_marker=marker,
                confidence="keyword_match",
            )

    label, marker = _INTENT_META[Intent.QA_ANSWER]
    return IntentResult(
        intent=Intent.QA_ANSWER,
        label=label,
        answer_marker=marker,
        confidence="default",
    )


# ===========================================================================
# Public: build_messages_for_intent
# ===========================================================================

def build_messages_for_intent(
    query: str,
    context: str,
    intent: Intent,
    history: list[Message],
) -> list[Message]:
    """
    Route the query to the correct prompt builder based on detected intent.

    For TEST_CASE, BUG_REPORT, SCENARIO, and CLICKUP_TASK:
      - History is NOT injected — structured outputs don't benefit from
        conversational context and it can confuse the template format.
      - The full query is passed as the feature/description/request arg.

    For QA_ANSWER:
      - History IS injected for conversational continuity.

    Args:
        query:   Original user query (not normalised).
        context: Formatted RAG context string from format_context().
        intent:  Classified intent from detect_intent().
        history: Conversation history from session memory.

    Returns:
        LLM-ready message list: [system, *optional_history, user_turn].
    """
    if intent == Intent.TEST_CASE:
        return build_test_case_messages(feature=query, context=context)

    elif intent == Intent.BUG_REPORT:
        return build_bug_report_messages(description=query, context=context)

    elif intent == Intent.SCENARIO:
        return build_test_scenario_messages(feature=query, context=context)

    elif intent == Intent.CLICKUP_TASK:
        return build_clickup_task_messages(request=query, context=context)

    else:  # Intent.QA_ANSWER — default
        return build_rag_messages_with_history(
            question=query,
            context=context,
            history=history,
        )


# ===========================================================================
# Public: extract_answer_for_intent
# ===========================================================================

def extract_answer_for_intent(raw: str, intent_result: IntentResult) -> str:
    """
    Strip prompt scaffolding from the raw LLM output.

    For structured intents (TEST_CASE, BUG_REPORT, SCENARIO, CLICKUP_TASK):
      The output starts at the first ─── separator line, which marks the
      beginning of the template block. Everything before it is dropped.

    For QA_ANSWER:
      Strip everything up to and including the last "Answer:" marker.

    Returns the raw string as-is if no marker is found (safe fallback).
    """
    marker = intent_result.answer_marker
    if not marker:
        return raw.strip()

    if marker == "────":
        # Find the first line of ─ characters (at least 10)
        idx = raw.find("────────────")
        if idx != -1:
            return raw[idx:].strip()
        return raw.strip()

    # QA_ANSWER — strip up to the last "Answer:" occurrence
    idx = raw.rfind(marker)
    if idx != -1:
        cleaned = raw[idx + len(marker):].strip()
        return cleaned if cleaned else raw.strip()

    return raw.strip()
