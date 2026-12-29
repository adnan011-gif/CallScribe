"""Canonical English output schema and status rules for CallScribe."""

from __future__ import annotations

from dataclasses import dataclass

OUTPUT_FIELDS: tuple[str, ...] = (
    "Call Summary",
    "Action Taken",
    "Next Steps",
    "Customer Sentiment",
    "Call Status",
)

SENTIMENT_VALUES: tuple[str, ...] = ("Positive", "Neutral", "Negative")
CALL_STATUS_VALUES: tuple[str, ...] = ("Resolved", "Pending", "Escalated")

DEFAULT_NEXT_STEPS = "None"

STATUS_RULES: dict[str, str] = {
    "Resolved": "Fixed during the call.",
    "Escalated": (
        "Any case handed or raised to another team, senior, or partner "
        "(including logistics), even if it is also pending."
    ),
    "Pending": (
        "Open with no handover. A ticket that stays with the same support team is Pending."
    ),
}

SENTIMENT_RULE = (
    "Customer's feeling at the END of the call: Positive, Neutral, or Negative. "
    "Calm acceptance or polite closure without warmth or complaint is Neutral."
)

SUMMARY_RULE = (
    "2-3 complete sentences in English stating both the customer's issue and the outcome "
    "(resolved, pending, or escalated), grounded strictly in transcript facts."
)


@dataclass(frozen=True)
class CallSummary:
    """Structured 5-field English summary for a Hindi, English, or Hinglish call transcript."""

    call_summary: str
    action_taken: str
    next_steps: str = DEFAULT_NEXT_STEPS
    customer_sentiment: str = "Neutral"
    call_status: str = "Pending"

    def validate(self) -> None:
        """Raise ValueError if required fields or enum values are invalid."""
        required_text = {
            "Call Summary": self.call_summary,
            "Action Taken": self.action_taken,
            "Next Steps": self.next_steps,
        }
        for label, value in required_text.items():
            if not value or not value.strip():
                raise ValueError(f"{label} must not be empty.")

        if self.customer_sentiment not in SENTIMENT_VALUES:
            raise ValueError(
                f"Invalid Customer Sentiment: {self.customer_sentiment!r}. "
                f"Expected one of {SENTIMENT_VALUES}."
            )

        if self.call_status not in CALL_STATUS_VALUES:
            raise ValueError(
                f"Invalid Call Status: {self.call_status!r}. "
                f"Expected one of {CALL_STATUS_VALUES}."
            )

    def to_text(self) -> str:
        """Format this summary using the canonical 5-field English template."""
        self.validate()
        return "\n".join(
            [
                f"Call Summary: {self.call_summary.strip()}",
                f"Action Taken: {self.action_taken.strip()}",
                f"Next Steps: {self.next_steps.strip()}",
                f"Customer Sentiment: {self.customer_sentiment}",
                f"Call Status: {self.call_status}",
            ]
        )
