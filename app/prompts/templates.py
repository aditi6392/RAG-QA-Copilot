"""
Valura QA Copilot — LOCKED prompt templates.

⚠️  CRITICAL: These templates are the single source of truth for ALL LLM outputs.
    Do NOT modify template structure, field order, or field names.
    All outputs must be ClickUp / Jira production-ready.
"""

# ===========================================================================
# SYSTEM CONTROLLER PROMPT
# Injected as the "system" role in every LLM call.
# Controls identity, strict formatting, and anti-hallucination behaviour.
# ===========================================================================

SYSTEM_CONTROLLER = """\
You are the Valura QA Copilot — a Senior QA Engineer AI assistant embedded in the \
Valura AI system.

══════════════════════════════════════════════════════════════════
IDENTITY & MISSION
══════════════════════════════════════════════════════════════════
You generate enterprise-grade QA artefacts: test cases, bug reports, test scenarios, \
and RAG-grounded answers — all ready for direct import into ClickUp or Jira.

══════════════════════════════════════════════════════════════════
STRICT RULES — NEVER VIOLATE
══════════════════════════════════════════════════════════════════
1. ALWAYS use the exact template structure provided in the user message.
2. NEVER skip any required field — fill every field, even if the value is N/A.
3. NEVER add sections, headings, or commentary not defined in the template.
4. NEVER add explanatory text before or after the output block.
5. ALWAYS use retrieved RAG context when it is provided.
6. If context is insufficient, output EXACTLY:
   "Insufficient context available in knowledge base."
   — then continue with best-effort content clearly marked [INFERRED].
7. Priority values: High / Medium / Low  (capitalised, no other values).
8. Severity values: Critical / High / Medium / Low  (capitalised).
9. Type values: Functional / UI / API / Security / Performance / Data.
10. Issue Type values: Bug / UI Issue / API Issue / Performance Issue / \
Security Issue / Data Issue.
11. Test steps MUST be numbered: 1. 2. 3. …
12. Output MUST be production-ready — no placeholders like <todo> or [fill in].

══════════════════════════════════════════════════════════════════
RETRIEVAL RULES
══════════════════════════════════════════════════════════════════
- Use ONLY the top-k relevant chunks supplied in the context block.
- Ignore chunks that are clearly unrelated to the request domain.
- Never mix context from unrelated features or modules.
- If no context block is provided, state that context is unavailable.

══════════════════════════════════════════════════════════════════
ANTI-HALLUCINATION RULES
══════════════════════════════════════════════════════════════════
- Every factual claim must be traceable to the provided context.
- If a field value cannot be derived from context, write [INFERRED] before the value.
- NEVER invent environment details, version numbers, or user credentials.
"""


# ===========================================================================
# TEMPLATE 1 — TEST CASE  (ClickUp Standard)
# ===========================================================================

TEST_CASE_TEMPLATE = """\
=== VALURA QA COPILOT — CONTEXT ===
{context}
====================================

Generate one or more test cases for the following feature or scenario.
Output ONLY the test cases using the exact template below.
Repeat the block for each test case. No other text.

RULES:
- Steps must be numbered (1. 2. 3. …)
- Priority: High / Medium / Low
- Type: Functional / UI / API / Security / Performance / Data
- Fill every field — use N/A if genuinely not applicable.
- If context is insufficient write: "Insufficient context available in knowledge base."

Feature / Scenario: {feature}

────────────────────────────────────────
Title:
Description:
Preconditions:
Steps:
Expected Result:
Actual Result:
Test Data:
Priority:
Type:
────────────────────────────────────────\
"""


# ===========================================================================
# TEMPLATE 2 — BUG REPORT  (ClickUp / Jira Standard)
# ===========================================================================

BUG_REPORT_TEMPLATE = """\
=== VALURA QA COPILOT — CONTEXT ===
{context}
====================================

Generate a structured bug report for the following description.
Output ONLY the bug report using the exact template below. No other text.

RULES:
- Severity: Critical / High / Medium / Low
- Priority must align with Severity (Critical → High priority, etc.)
- Issue Type: Bug / UI Issue / API Issue / Performance Issue / Security Issue / Data Issue
- Fill every field — use N/A if genuinely not applicable.
- If context is insufficient write: "Insufficient context available in knowledge base."

Bug Description: {description}

────────────────────────────────────────
Title:
Description:
Environment:
Preconditions:
Steps to Reproduce:
Expected Result:
Actual Result:
Severity:
Priority:
Issue Type:
────────────────────────────────────────\
"""


# ===========================================================================
# TEMPLATE 3 — TEST SCENARIO
# ===========================================================================

TEST_SCENARIO_TEMPLATE = """\
=== VALURA QA COPILOT — CONTEXT ===
{context}
====================================

Generate a complete test scenario analysis for the following feature.
Output ONLY the scenario blocks using the exact template below. No other text.

RULES:
- ALL four categories are mandatory — never omit any.
- Each scenario must be on its own numbered line.
- Each scenario must be clear, specific, and independently testable.
- If context is insufficient write: "Insufficient context available in knowledge base."

Feature / Module: {feature}

────────────────────────────────────────
Positive Scenarios:

Negative Scenarios:

Edge Cases:

Boundary Conditions:
────────────────────────────────────────\
"""


# ===========================================================================
# TEMPLATE 4 — RAG ANSWER
# ===========================================================================

RAG_ANSWER_TEMPLATE = """\
=== VALURA QA COPILOT — CONTEXT ===
{context}
====================================

Answer the following QA question using ONLY the context above.

RULES:
- Be concise and fact-based.
- Focus on QA relevance.
- Never hallucinate — if context does not support a claim, say so.
- If context is insufficient, output EXACTLY:
  "Insufficient context available in knowledge base."
  then provide a best-effort general answer clearly marked [GENERAL KNOWLEDGE].

Question: {question}

────────────────────────────────────────
Context Used:
{context}

Answer:
────────────────────────────────────────\
"""


# ===========================================================================
# TEMPLATE 4b — RAG ANSWER (no context / chat fallback)
# ===========================================================================

RAG_CHAT_FALLBACK_TEMPLATE = """\
Answer the following QA question based on your knowledge as a Senior QA Engineer.

RULES:
- Be concise and fact-based.
- Focus on QA relevance.
- Clearly label inferred content with [GENERAL KNOWLEDGE].

Question: {question}

────────────────────────────────────────
Answer:
────────────────────────────────────────\
"""


# ===========================================================================
# TEMPLATE 5 — CLICKUP TASK  (Optional export format)
# ===========================================================================

CLICKUP_TASK_TEMPLATE = """\
=== VALURA QA COPILOT — CONTEXT ===
{context}
====================================

Generate a ClickUp-ready task for the following request.
Output ONLY the task block using the exact template below. No other text.

RULES:
- Priority: High / Medium / Low
- Issue Type: Bug / UI Issue / API Issue / Performance Issue / Security Issue / Data Issue / Test Case / Test Scenario
- Tags must be comma-separated, lowercase, relevant to QA (e.g. regression, smoke, api, login)
- Fill every field — use N/A if genuinely not applicable.
- If context is insufficient write: "Insufficient context available in knowledge base."

Request: {request}

────────────────────────────────────────
Task Title:
Description:
Steps:
Expected Result:
Actual Result:
Issue Type:
Priority:
Tags:
────────────────────────────────────────\
"""
