"""
TC-PROMPT-* — Prompt template and builder unit tests.

Covers:
  TC-PROMPT-01  SYSTEM_CONTROLLER is present in every message list
  TC-PROMPT-02  System role is always "system", user role is always "user"
  TC-PROMPT-03  _safe_context replaces empty string with fallback
  TC-PROMPT-04  _safe_context replaces whitespace-only with fallback
  TC-PROMPT-05  _safe_context passes through valid context unchanged
  TC-PROMPT-06  Test case template contains all 8 required fields
  TC-PROMPT-07  Bug report template contains all 7 required fields
  TC-PROMPT-08  Test scenario template contains all 4 mandatory categories
  TC-PROMPT-09  RAG answer template injects context and question
  TC-PROMPT-10  ClickUp task template contains all 8 required fields
  TC-PROMPT-11  Chat fallback template contains [GENERAL KNOWLEDGE] instruction
  TC-PROMPT-12  build_rag_messages injects both context and question
  TC-PROMPT-13  build_test_case_messages injects feature into prompt
  TC-PROMPT-14  build_bug_report_messages injects description into prompt
  TC-PROMPT-15  build_test_scenario_messages injects feature into prompt
  TC-PROMPT-16  build_clickup_task_messages injects request into prompt
  TC-PROMPT-17  All builders produce exactly 2 messages [system, user]
  TC-PROMPT-18  Insufficient context string propagates to all builders
"""
from __future__ import annotations

import pytest

from app.prompts.templates import (
    SYSTEM_CONTROLLER,
    TEST_CASE_TEMPLATE,
    BUG_REPORT_TEMPLATE,
    TEST_SCENARIO_TEMPLATE,
    RAG_ANSWER_TEMPLATE,
    RAG_CHAT_FALLBACK_TEMPLATE,
    CLICKUP_TASK_TEMPLATE,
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
# TC-PROMPT-01 … TC-PROMPT-02  System controller presence
# ===========================================================================

class TestSystemController:

    BUILDERS = [
        lambda: build_rag_messages("q?", "some context here"),
        lambda: build_chat_messages("q?"),
        lambda: build_test_case_messages("Login feature", "context here"),
        lambda: build_bug_report_messages("crash on login", "context here"),
        lambda: build_test_scenario_messages("Payments", "context here"),
        lambda: build_clickup_task_messages("write test cases", "context here"),
    ]

    @pytest.mark.parametrize("builder", BUILDERS)
    def test_system_controller_in_every_call(self, builder):
        """TC-PROMPT-01: SYSTEM_CONTROLLER content appears in the system message."""
        messages = builder()
        system_content = next(m["content"] for m in messages if m["role"] == "system")
        # Check a distinctive phrase unique to SYSTEM_CONTROLLER
        assert "Valura QA Copilot" in system_content

    @pytest.mark.parametrize("builder", BUILDERS)
    def test_role_assignment(self, builder):
        """TC-PROMPT-02: First message is 'system', second is 'user'."""
        messages = builder()
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    @pytest.mark.parametrize("builder", BUILDERS)
    def test_exactly_two_messages(self, builder):
        """TC-PROMPT-17: All builders produce exactly [system, user] — no extras."""
        messages = builder()
        assert len(messages) == 2


# ===========================================================================
# TC-PROMPT-03 … TC-PROMPT-05  _safe_context
# ===========================================================================

class TestSafeContext:

    def test_empty_string_returns_fallback(self):
        """TC-PROMPT-03: Empty string is replaced with the insufficient context message."""
        assert _safe_context("") == _INSUFFICIENT_CONTEXT

    def test_whitespace_only_returns_fallback(self):
        """TC-PROMPT-04: Whitespace-only string is treated as empty."""
        assert _safe_context("   \n\t  ") == _INSUFFICIENT_CONTEXT

    def test_valid_context_passes_through(self):
        """TC-PROMPT-05: Non-empty context is returned stripped."""
        ctx = "  Some valid context content.  "
        assert _safe_context(ctx) == "Some valid context content."

    def test_fallback_message_is_not_empty(self):
        """Fallback string must be non-empty and descriptive."""
        assert len(_INSUFFICIENT_CONTEXT) > 10
        assert "knowledge base" in _INSUFFICIENT_CONTEXT.lower()


# ===========================================================================
# TC-PROMPT-06 … TC-PROMPT-11  Template field coverage
# ===========================================================================

class TestTemplateFields:

    # Required fields per template (locked by the spec)
    TEST_CASE_FIELDS = [
        "Title:", "Description:", "Steps:", "Expected Result:",
        "Actual Result:", "Test Data:", "Priority:", "Type:",
    ]
    BUG_REPORT_FIELDS = [
        "Title:", "Description:", "Environment:", "Preconditions:", "Steps to Reproduce:",
        "Expected Result:", "Actual Result:", "Severity:", "Priority:", "Issue Type:",
    ]
    SCENARIO_CATEGORIES = [
        "Positive Scenarios:", "Negative Scenarios:",
        "Edge Cases:", "Boundary Conditions:",
    ]
    CLICKUP_FIELDS = [
        "Task Title:", "Description:", "Steps:", "Expected Result:",
        "Actual Result:", "Issue Type:", "Priority:", "Tags:",
    ]

    @pytest.mark.parametrize("field", TEST_CASE_FIELDS)
    def test_test_case_template_has_field(self, field):
        """TC-PROMPT-06: Test case template contains every required ClickUp field."""
        rendered = TEST_CASE_TEMPLATE.format(context="ctx", feature="Login")
        assert field in rendered, f"Missing required field: {field!r}"

    @pytest.mark.parametrize("field", BUG_REPORT_FIELDS)
    def test_bug_report_template_has_field(self, field):
        """TC-PROMPT-07: Bug report template contains every required field."""
        rendered = BUG_REPORT_TEMPLATE.format(context="ctx", description="Login crash")
        assert field in rendered, f"Missing required field: {field!r}"

    @pytest.mark.parametrize("category", SCENARIO_CATEGORIES)
    def test_scenario_template_has_category(self, category):
        """TC-PROMPT-08: Test scenario template contains all 4 mandatory categories."""
        rendered = TEST_SCENARIO_TEMPLATE.format(context="ctx", feature="Payments")
        assert category in rendered, f"Missing mandatory category: {category!r}"

    def test_rag_answer_template_has_context_and_question_placeholders(self):
        """TC-PROMPT-09: RAG answer template injects both context and question."""
        rendered = RAG_ANSWER_TEMPLATE.format(context="ctx_value", question="q_value")
        assert "ctx_value" in rendered
        assert "q_value" in rendered

    @pytest.mark.parametrize("field", CLICKUP_FIELDS)
    def test_clickup_task_template_has_field(self, field):
        """TC-PROMPT-10: ClickUp task template contains all required fields."""
        rendered = CLICKUP_TASK_TEMPLATE.format(context="ctx", request="Create test")
        assert field in rendered, f"Missing required field: {field!r}"

    def test_chat_fallback_contains_general_knowledge_instruction(self):
        """TC-PROMPT-11: Chat fallback instructs LLM to use [GENERAL KNOWLEDGE] label."""
        assert "GENERAL KNOWLEDGE" in RAG_CHAT_FALLBACK_TEMPLATE

    def test_system_controller_contains_all_priority_values(self):
        """SYSTEM_CONTROLLER must enumerate valid Priority values."""
        for val in ["High", "Medium", "Low"]:
            assert val in SYSTEM_CONTROLLER

    def test_system_controller_contains_all_severity_values(self):
        """SYSTEM_CONTROLLER must enumerate valid Severity values."""
        for val in ["Critical", "High", "Medium", "Low"]:
            assert val in SYSTEM_CONTROLLER

    def test_system_controller_contains_type_values(self):
        """SYSTEM_CONTROLLER must enumerate valid Type values."""
        for val in ["Functional", "UI", "API", "Security", "Performance", "Data"]:
            assert val in SYSTEM_CONTROLLER

    def test_system_controller_contains_issue_type_values(self):
        """SYSTEM_CONTROLLER must enumerate valid Issue Type values."""
        for val in ["Bug", "UI Issue", "API Issue", "Performance Issue"]:
            assert val in SYSTEM_CONTROLLER

    def test_system_controller_numbered_steps_rule(self):
        """SYSTEM_CONTROLLER must require numbered steps."""
        assert "numbered" in SYSTEM_CONTROLLER.lower() or "1. 2. 3." in SYSTEM_CONTROLLER


# ===========================================================================
# TC-PROMPT-12 … TC-PROMPT-16  Builder content injection
# ===========================================================================

class TestBuilderInjection:

    def test_build_rag_messages_injects_context_and_question(self):
        """TC-PROMPT-12: RAG builder injects both context and question into user message."""
        messages = build_rag_messages(
            question="What is SIP?",
            context="SIP is a periodic investment plan."
        )
        user_content = messages[1]["content"]
        assert "What is SIP?" in user_content
        assert "SIP is a periodic investment plan." in user_content

    def test_build_test_case_messages_injects_feature(self):
        """TC-PROMPT-13: Test case builder injects feature name into user message."""
        messages = build_test_case_messages(
            feature="User Login",
            context="Login uses email and password."
        )
        user_content = messages[1]["content"]
        assert "User Login" in user_content

    def test_build_bug_report_messages_injects_description(self):
        """TC-PROMPT-14: Bug report builder injects description into user message."""
        messages = build_bug_report_messages(
            description="Login fails with correct password",
            context="Auth module spec."
        )
        user_content = messages[1]["content"]
        assert "Login fails with correct password" in user_content

    def test_build_test_scenario_messages_injects_feature(self):
        """TC-PROMPT-15: Test scenario builder injects feature into user message."""
        messages = build_test_scenario_messages(
            feature="Payment Gateway",
            context="Payment gateway supports UPI and cards."
        )
        user_content = messages[1]["content"]
        assert "Payment Gateway" in user_content

    def test_build_clickup_task_messages_injects_request(self):
        """TC-PROMPT-16: ClickUp task builder injects request into user message."""
        messages = build_clickup_task_messages(
            request="Write smoke test for login",
            context="Login module spec."
        )
        user_content = messages[1]["content"]
        assert "Write smoke test for login" in user_content

    def test_build_rag_messages_with_empty_context_uses_fallback(self):
        """TC-PROMPT-18: Empty context propagates the insufficient context fallback string."""
        messages = build_rag_messages(question="What is SIP?", context="")
        user_content = messages[1]["content"]
        assert _INSUFFICIENT_CONTEXT in user_content

    def test_build_test_case_messages_with_empty_context_uses_fallback(self):
        """TC-PROMPT-18: Empty context in test case builder propagates fallback."""
        messages = build_test_case_messages(feature="Login", context="")
        assert _INSUFFICIENT_CONTEXT in messages[1]["content"]

    def test_build_bug_report_messages_with_empty_context_uses_fallback(self):
        """TC-PROMPT-18: Empty context in bug report builder propagates fallback."""
        messages = build_bug_report_messages(description="Login crash", context="")
        assert _INSUFFICIENT_CONTEXT in messages[1]["content"]
