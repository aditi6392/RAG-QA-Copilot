"""
TC-FMT-* — Output format and ClickUp/Jira structure validation tests.

These tests validate that the locked templates produce structurally correct,
production-ready output by asserting on the rendered prompt structure and on
mocked LLM responses that simulate what the model returns.

Covers:
  TC-FMT-01  Test case prompt contains all 8 locked field labels
  TC-FMT-02  Bug report prompt contains all 7 locked field labels
  TC-FMT-03  Test scenario prompt contains all 4 mandatory categories
  TC-FMT-04  ClickUp task prompt contains all 8 locked field labels
  TC-FMT-05  Priority rule is present in test case prompt
  TC-FMT-06  Severity rule is present in bug report prompt
  TC-FMT-07  Issue Type enum is present in bug report prompt
  TC-FMT-08  Type enum is present in test case prompt
  TC-FMT-09  Numbered steps rule is present in test case prompt
  TC-FMT-10  No extra text instruction is present in every generation template
  TC-FMT-11  Context block header appears in every template's rendered output
  TC-FMT-12  validate_test_case_output passes for a correctly formatted string
  TC-FMT-13  validate_test_case_output fails when a required field is missing
  TC-FMT-14  validate_bug_report_output passes for a correctly formatted string
  TC-FMT-15  validate_bug_report_output fails when a required field is missing
  TC-FMT-16  validate_scenario_output passes when all 4 categories are present
  TC-FMT-17  validate_scenario_output fails when a category is missing
  TC-FMT-18  validate_clickup_task_output passes for a correctly formatted string
"""
from __future__ import annotations

import re
import pytest

from app.prompts.templates import (
    TEST_CASE_TEMPLATE,
    BUG_REPORT_TEMPLATE,
    TEST_SCENARIO_TEMPLATE,
    CLICKUP_TASK_TEMPLATE,
    RAG_ANSWER_TEMPLATE,
)
from app.prompts.builder import (
    build_test_case_messages,
    build_bug_report_messages,
    build_test_scenario_messages,
    build_clickup_task_messages,
)


# ---------------------------------------------------------------------------
# Output validators (mirrors what a ClickUp API integration would check)
# ---------------------------------------------------------------------------

REQUIRED_TEST_CASE_FIELDS   = ["Title:", "Description:", "Steps:", "Expected Result:",
                                "Actual Result:", "Test Data:", "Priority:", "Type:"]
REQUIRED_BUG_REPORT_FIELDS  = ["Title:", "Description:", "Environment:", "Preconditions:",
                                "Steps to Reproduce:", "Expected Result:", "Actual Result:",
                                "Severity:", "Priority:", "Issue Type:"]
REQUIRED_SCENARIO_CATEGORIES = ["Positive Scenarios:", "Negative Scenarios:",
                                 "Edge Cases:", "Boundary Conditions:"]
REQUIRED_CLICKUP_FIELDS     = ["Task Title:", "Description:", "Steps:", "Expected Result:",
                                "Actual Result:", "Issue Type:", "Priority:", "Tags:"]

VALID_PRIORITIES   = {"High", "Medium", "Low"}
VALID_SEVERITIES   = {"Critical", "High", "Medium", "Low"}
VALID_TYPES        = {"Functional", "UI", "API", "Security", "Performance", "Data"}
VALID_ISSUE_TYPES  = {"Bug", "UI Issue", "API Issue", "Performance Issue",
                       "Security Issue", "Data Issue"}


def validate_test_case_output(text: str) -> tuple[bool, list[str]]:
    """Return (passed, list_of_failures) for a test case LLM output."""
    failures = []
    for field in REQUIRED_TEST_CASE_FIELDS:
        if field not in text:
            failures.append(f"Missing field: {field!r}")
    return len(failures) == 0, failures


def validate_bug_report_output(text: str) -> tuple[bool, list[str]]:
    """Return (passed, list_of_failures) for a bug report LLM output."""
    failures = []
    for field in REQUIRED_BUG_REPORT_FIELDS:
        if field not in text:
            failures.append(f"Missing field: {field!r}")
    return len(failures) == 0, failures


def validate_scenario_output(text: str) -> tuple[bool, list[str]]:
    """Return (passed, list_of_failures) for a test scenario LLM output."""
    failures = []
    for cat in REQUIRED_SCENARIO_CATEGORIES:
        if cat not in text:
            failures.append(f"Missing category: {cat!r}")
    return len(failures) == 0, failures


def validate_clickup_task_output(text: str) -> tuple[bool, list[str]]:
    """Return (passed, list_of_failures) for a ClickUp task LLM output."""
    failures = []
    for field in REQUIRED_CLICKUP_FIELDS:
        if field not in text:
            failures.append(f"Missing field: {field!r}")
    return len(failures) == 0, failures


# ===========================================================================
# TC-FMT-01 … TC-FMT-10  Template structural rules
# ===========================================================================

class TestTemplateStructuralRules:

    @pytest.mark.parametrize("field", REQUIRED_TEST_CASE_FIELDS)
    def test_test_case_template_contains_field(self, field):
        """TC-FMT-01: Each required field label is present in the test case template."""
        rendered = TEST_CASE_TEMPLATE.format(context="ctx", feature="Login")
        assert field in rendered

    @pytest.mark.parametrize("field", REQUIRED_BUG_REPORT_FIELDS)
    def test_bug_report_template_contains_field(self, field):
        """TC-FMT-02: Each required field label is present in the bug report template."""
        rendered = BUG_REPORT_TEMPLATE.format(context="ctx", description="Login crash")
        assert field in rendered

    @pytest.mark.parametrize("category", REQUIRED_SCENARIO_CATEGORIES)
    def test_scenario_template_contains_category(self, category):
        """TC-FMT-03: Each mandatory category is present in the scenario template."""
        rendered = TEST_SCENARIO_TEMPLATE.format(context="ctx", feature="Payments")
        assert category in rendered

    @pytest.mark.parametrize("field", REQUIRED_CLICKUP_FIELDS)
    def test_clickup_template_contains_field(self, field):
        """TC-FMT-04: Each required field label is present in the ClickUp task template."""
        rendered = CLICKUP_TASK_TEMPLATE.format(context="ctx", request="Write test")
        assert field in rendered

    def test_test_case_template_specifies_priority_values(self):
        """TC-FMT-05: Test case template enumerates valid Priority values."""
        rendered = TEST_CASE_TEMPLATE.format(context="ctx", feature="Login")
        assert "High" in rendered and "Medium" in rendered and "Low" in rendered

    def test_bug_report_template_specifies_severity_values(self):
        """TC-FMT-06: Bug report template enumerates valid Severity values."""
        rendered = BUG_REPORT_TEMPLATE.format(context="ctx", description="Crash")
        assert "Critical" in rendered
        assert "High" in rendered

    def test_bug_report_template_specifies_issue_type_values(self):
        """TC-FMT-07: Bug report template lists valid Issue Type values."""
        rendered = BUG_REPORT_TEMPLATE.format(context="ctx", description="Crash")
        for issue_type in ["Bug", "UI Issue", "API Issue"]:
            assert issue_type in rendered

    def test_test_case_template_specifies_type_values(self):
        """TC-FMT-08: Test case template enumerates valid Type values."""
        rendered = TEST_CASE_TEMPLATE.format(context="ctx", feature="Login")
        for t in ["Functional", "UI", "API", "Security"]:
            assert t in rendered

    def test_test_case_template_requires_numbered_steps(self):
        """TC-FMT-09: Test case template instructs the LLM to number steps."""
        rendered = TEST_CASE_TEMPLATE.format(context="ctx", feature="Login")
        assert "numbered" in rendered.lower() or "1. 2. 3." in rendered

    def test_all_generation_templates_have_no_extra_text_instruction(self):
        """TC-FMT-10: Every generation template instructs 'No other text'."""
        templates = [
            TEST_CASE_TEMPLATE.format(context="c", feature="f"),
            BUG_REPORT_TEMPLATE.format(context="c", description="d"),
            TEST_SCENARIO_TEMPLATE.format(context="c", feature="f"),
            CLICKUP_TASK_TEMPLATE.format(context="c", request="r"),
        ]
        for tmpl in templates:
            assert "no other text" in tmpl.lower(), (
                f"Template missing 'No other text' instruction:\n{tmpl[:120]}"
            )

    def test_context_block_header_in_all_templates(self):
        """TC-FMT-11: Valura context block header appears in every generation template."""
        templates = [
            TEST_CASE_TEMPLATE.format(context="c", feature="f"),
            BUG_REPORT_TEMPLATE.format(context="c", description="d"),
            TEST_SCENARIO_TEMPLATE.format(context="c", feature="f"),
            CLICKUP_TASK_TEMPLATE.format(context="c", request="r"),
            RAG_ANSWER_TEMPLATE.format(context="c", question="q"),
        ]
        for tmpl in templates:
            assert "VALURA QA COPILOT" in tmpl, (
                f"Template missing Valura header:\n{tmpl[:120]}"
            )


# ===========================================================================
# TC-FMT-12 … TC-FMT-18  Output validators against simulated LLM responses
# ===========================================================================

# A correctly structured test case (simulates model output)
GOOD_TEST_CASE = """\
────────────────────────────────────────
Title: Login with valid credentials
Description: Verify that a registered user can log in with correct email and password.
Steps:
1. Navigate to the login page.
2. Enter a valid registered email address.
3. Enter the correct password.
4. Click the Login button.
Expected Result: User is redirected to the dashboard.
Actual Result: N/A
Test Data: email=user@valura.com, password=ValidPass123
Priority: High
Type: Functional
────────────────────────────────────────"""

# A correctly structured bug report
GOOD_BUG_REPORT = """\
────────────────────────────────────────
Title: Login fails with correct password
Description: User is unable to log in despite entering the correct credentials.
Environment: Production — Chrome 125 / Windows 11
Steps:
1. Navigate to https://app.valura.com/login
2. Enter email: user@valura.com
3. Enter password: CorrectPass!
4. Click Login
Expected Result: User is redirected to the dashboard.
Actual Result: Error message "Invalid credentials" is displayed.
Issue Type: Bug
────────────────────────────────────────"""

# A correctly structured test scenario
GOOD_SCENARIO = """\
────────────────────────────────────────
Positive Scenarios:
1. User logs in with valid credentials and is redirected to dashboard.

Negative Scenarios:
1. User enters wrong password and sees an error message.

Edge Cases:
1. User enters password with leading/trailing spaces.

Boundary Conditions:
1. Password at minimum length (8 chars).
────────────────────────────────────────"""

# A correctly structured ClickUp task
GOOD_CLICKUP_TASK = """\
────────────────────────────────────────
Task Title: Verify login with valid credentials
Description: Smoke test for the login module.
Steps:
1. Go to login page.
2. Enter valid credentials.
3. Submit.
Expected Result: Dashboard loads.
Actual Result: N/A
Issue Type: Test Case
Priority: High
Tags: smoke, login, regression
────────────────────────────────────────"""


class TestOutputValidators:

    def test_valid_test_case_passes(self):
        """TC-FMT-12: Correctly formatted test case passes all field checks."""
        passed, failures = validate_test_case_output(GOOD_TEST_CASE)
        assert passed, f"Unexpected failures: {failures}"

    def test_test_case_missing_field_fails(self):
        """TC-FMT-13: Test case missing 'Priority:' is flagged as invalid."""
        incomplete = GOOD_TEST_CASE.replace("Priority: High", "")
        passed, failures = validate_test_case_output(incomplete)
        assert not passed
        assert any("Priority:" in f for f in failures)

    def test_valid_bug_report_passes(self):
        """TC-FMT-14: Correctly formatted bug report passes all field checks."""
        passed, failures = validate_bug_report_output(GOOD_BUG_REPORT)
        assert passed, f"Unexpected failures: {failures}"

    def test_bug_report_missing_environment_fails(self):
        """TC-FMT-15: Bug report missing 'Environment:' is flagged."""
        incomplete = GOOD_BUG_REPORT.replace("Environment:", "Env:")
        passed, failures = validate_bug_report_output(incomplete)
        assert not passed
        assert any("Environment:" in f for f in failures)

    def test_valid_scenario_passes(self):
        """TC-FMT-16: All 4 scenario categories present → passes."""
        passed, failures = validate_scenario_output(GOOD_SCENARIO)
        assert passed, f"Unexpected failures: {failures}"

    def test_scenario_missing_edge_cases_fails(self):
        """TC-FMT-17: Scenario missing 'Edge Cases:' is flagged."""
        incomplete = GOOD_SCENARIO.replace("Edge Cases:", "Edge:")
        passed, failures = validate_scenario_output(incomplete)
        assert not passed
        assert any("Edge Cases:" in f for f in failures)

    def test_valid_clickup_task_passes(self):
        """TC-FMT-18: Correctly formatted ClickUp task passes all field checks."""
        passed, failures = validate_clickup_task_output(GOOD_CLICKUP_TASK)
        assert passed, f"Unexpected failures: {failures}"

    def test_clickup_task_missing_tags_fails(self):
        incomplete = GOOD_CLICKUP_TASK.replace("Tags: smoke, login, regression", "")
        passed, failures = validate_clickup_task_output(incomplete)
        assert not passed
        assert any("Tags:" in f for f in failures)


# ===========================================================================
# Priority / Severity enum validation
# ===========================================================================

class TestEnumValidation:

    @pytest.mark.parametrize("valid", ["High", "Medium", "Low"])
    def test_valid_priorities_accepted(self, valid):
        assert valid in VALID_PRIORITIES

    @pytest.mark.parametrize("invalid", ["URGENT", "Low priority", "medium", "P1"])
    def test_invalid_priorities_rejected(self, invalid):
        assert invalid not in VALID_PRIORITIES

    @pytest.mark.parametrize("valid", ["Critical", "High", "Medium", "Low"])
    def test_valid_severities_accepted(self, valid):
        assert valid in VALID_SEVERITIES

    @pytest.mark.parametrize("valid", ["Functional", "UI", "API", "Security", "Performance", "Data"])
    def test_valid_types_accepted(self, valid):
        assert valid in VALID_TYPES

    @pytest.mark.parametrize("invalid", ["functional", "UX", "Backend", "Integration"])
    def test_invalid_types_rejected(self, invalid):
        assert invalid not in VALID_TYPES
