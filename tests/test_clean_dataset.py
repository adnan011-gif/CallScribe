"""Tests for scripts/clean_dataset.py and new resolution/tense rules."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import clean_dataset as cd  # noqa: E402
import generate_data as gd  # noqa: E402


def _base_record(**overrides) -> dict:
    rec = {
        "sample_id": "t_001",
        "domain": "e-commerce",
        "language": "hinglish",
        "scenario": "test",
        "transcript": (
            "Agent: Namaste, main aapki kaise help kar sakta hoon?\n"
            "Customer: Mera order ORD-12345678 jo 16 May ko deliver hona tha, nahi mila.\n"
            "Agent: Accha, main isse logistics team ko escalate kar raha hoon.\n"
            "Customer: Theek hai, jaldi batayiye."
        ),
        "call_summary": "Customer reported order ORD-12345678, placed on 16 May, was not received. Agent escalated it to the logistics team.",
        "customer_issue": "Order not received.",
        "action_taken": "Agent escalated the case to the logistics team.",
        "resolution": "Escalated to logistics team.",
        "next_steps": "Logistics team to investigate.",
        "customer_sentiment": "Negative",
        "call_status": "Escalated",
    }
    rec.update(overrides)
    return rec


def test_clean_normalizes_resolution_tense_and_date() -> None:
    rec = _base_record()
    cleaned, changes = cd.clean_record(rec)
    assert cleaned is not None
    assert cleaned["resolution"] == "Not yet resolved"
    assert "expected for delivery on 16 May" in cleaned["call_summary"]
    assert "is escalating" in cleaned["call_summary"].lower()
    assert "is escalating" in cleaned["action_taken"].lower()
    assert "resolution_normalized" in changes

    # Idempotent on second pass.
    cleaned2, changes2 = cd.clean_record(cleaned)
    assert cleaned2 is not None
    assert changes2 == []


def test_clean_fixes_ordered_vs_delivered_date() -> None:
    rec = _base_record(
        transcript=(
            "Agent: Namaste, main aapki help kar rahi hoon.\n"
            "Customer: Maine laptop ****1293 mangwaya tha 22 April ko, damage nikla hai.\n"
            "Agent: Accha, maine ticket TKT-11223344 bana diya hai aur grievance team ko bhej diya hai.\n"
            "Customer: Theek hai."
        ),
        call_summary="Customer reported a damaged laptop from order ****1293 delivered on 22 April. Agent created ticket TKT-11223344 and escalated it.",
        action_taken="Agent created ticket TKT-11223344 and escalated it.",
    )
    cleaned, changes = cd.clean_record(rec)
    assert cleaned is not None
    assert "ordered on 22 April" in cleaned["call_summary"]
    assert cleaned["resolution"] == "Not yet resolved"
    assert any(c.startswith("date_ordered") for c in changes)


def test_validate_record_rejects_bad_resolution_for_pending_or_escalated() -> None:
    rec = _base_record(resolution="Escalated to logistics team.")
    errs = gd.validate_record(rec)
    assert any("Not yet resolved" in e for e in errs)


def test_clean_fixes_cs_00258_removes_collected_claim() -> None:
    rec = _base_record(
        sample_id="cs_00258",
        domain="banking",
        call_status="Pending",
        customer_sentiment="Neutral",
        transcript=(
            "Agent: Bank support, main aapki kya madad kar sakti hoon?\n"
            "Customer: Mera cheque book pending hai, TKT-77790598.\n"
            "Agent: Haan, delivery address confirm karna hai.\n"
            "Customer: Main aapko ghar ka address bata deta hoon.\n"
            "Agent: Theek hai, main address note kar leti hoon, dispatch team ko bhej dungi."
        ),
        action_taken="Agent collected the updated delivery address from the customer.",
        resolution="Not yet resolved.",
    )
    cleaned, _ = cd.clean_record(rec)
    assert cleaned is not None
    assert "collected" not in cleaned["action_taken"].lower()
    assert cleaned["resolution"] == "Not yet resolved"
