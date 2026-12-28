"""Tests for src/callscribe/schema.py."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from callscribe.schema import (  # noqa: E402
    CALL_STATUS_VALUES,
    DEFAULT_NEXT_STEPS,
    DEFAULT_RESOLUTION,
    OUTPUT_FIELDS,
    SENTIMENT_VALUES,
    STATUS_RULES,
    CallSummary,
)


def test_schema_constants_match_spec() -> None:
    assert OUTPUT_FIELDS == (
        "Call Summary",
        "Customer Issue",
        "Action Taken",
        "Resolution",
        "Next Steps",
        "Customer Sentiment",
        "Call Status",
    )
    assert SENTIMENT_VALUES == ("Positive", "Neutral", "Negative")
    assert CALL_STATUS_VALUES == ("Resolved", "Pending", "Escalated")
    assert set(STATUS_RULES.keys()) == set(CALL_STATUS_VALUES)
    assert DEFAULT_RESOLUTION == "Not yet resolved"
    assert DEFAULT_NEXT_STEPS == "None"


def test_call_summary_to_text_with_defaults() -> None:
    summary = CallSummary(
        call_summary=(
            "The customer reported a failed UPI payment where money was debited. "
            "The agent checked the transaction ID and raised a ticket with the payments team."
        ),
        customer_issue="Debited amount for a failed UPI transaction.",
        action_taken="Verified transaction details and escalated the ticket.",
        customer_sentiment="Negative",
        call_status="Escalated",
    )
    rendered = summary.to_text()
    lines = rendered.splitlines()
    assert len(lines) == 7
    assert [line.split(":", 1)[0] for line in lines] == list(OUTPUT_FIELDS)
    assert "Resolution: Not yet resolved" in lines
    assert "Next Steps: None" in lines
    assert "Customer Sentiment: Negative" in lines
    assert "Call Status: Escalated" in lines


def test_call_summary_rejects_invalid_sentiment() -> None:
    summary = CallSummary(
        call_summary="One sentence. Two sentences.",
        customer_issue="Login issue.",
        action_taken="Reset password.",
        customer_sentiment="Angry",
        call_status="Resolved",
    )
    with pytest.raises(ValueError, match="Customer Sentiment"):
        summary.validate()


def test_call_summary_rejects_invalid_status() -> None:
    summary = CallSummary(
        call_summary="One sentence. Two sentences.",
        customer_issue="Login issue.",
        action_taken="Reset password.",
        customer_sentiment="Positive",
        call_status="Closed",
    )
    with pytest.raises(ValueError, match="Call Status"):
        summary.validate()


def test_call_summary_rejects_empty_text_field() -> None:
    summary = CallSummary(
        call_summary="   ",
        customer_issue="Billing discrepancy.",
        action_taken="Checked invoice.",
    )
    with pytest.raises(ValueError, match="Call Summary"):
        summary.validate()
