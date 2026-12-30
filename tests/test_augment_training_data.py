"""Tests for scripts/augment_training_data.py (training-only, strictly grounded)."""

from __future__ import annotations

from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import augment_training_data as aug  # noqa: E402
from callscribe.inference import check_quality_flags  # noqa: E402


def test_refuses_val_test_and_handwritten_paths(tmp_path: Path) -> None:
    for bad in ("val.jsonl", "test.jsonl", "handwritten_test/calls.jsonl", "regression_calls/regression_3.jsonl"):
        p = tmp_path / bad
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="REFUSED"):
            aug.augment_training_file(p, tmp_path / "out.jsonl")


def test_augmentation_lists_exclude_regression_call_brands_and_prefixes() -> None:
    all_brands = {b.lower() for bs in aug.DOMAIN_BRANDS.values() for b in bs}
    for banned_brand in ("abc bank", "fastnet", "shopkart"):
        assert banned_brand not in all_brands
    all_prefixes = {pref.upper() for ps in aug.ID_PREFIX_POOL.values() for pref, _n in ps}
    for banned_prefix in ("TXN", "CMP", "FN", "SK"):
        assert banned_prefix not in all_prefixes


def test_consistent_id_amount_date_timeline_and_greeting_augmentation() -> None:
    orig = {
        "sample_id": "cs_test1",
        "domain": "e-commerce",
        "language": "hinglish",
        "transcript": (
            "Agent: Namaste, e-commerce support mein aapka swagat hai.\n"
            "Customer: Mera order ORD-12345678 jo 15 March ko ordered tha, ₹1,850 ka hai.\n"
            "Agent: Maine ticket TKT-98765432 bana diya hai. 48 hours mein update milega.\n"
            "Customer: Theek hai."
        ),
        "call_summary": (
            "Customer reported an issue with order ORD-12345678 worth ₹1,850 from 15 March. "
            "Agent created ticket TKT-98765432 and promised an update within 48 hours."
        ),
        "action_taken": "Agent created ticket TKT-98765432.",
        "next_steps": "Agent to update within 48 hours.",
        "customer_sentiment": "Neutral",
        "call_status": "Pending",
    }
    out, edits = aug._augment_single_record(orig, random.Random(42))
    assert out["sample_id"] == "cs_test1_aug1"
    assert "ORD-12345678" not in out["transcript"]
    assert "ORD-12345678" not in out["call_summary"]
    assert "TKT-98765432" not in out["transcript"]
    assert "TKT-98765432" not in out["action_taken"]
    assert "1,850" not in out["transcript"]
    assert "1,850" not in out["call_summary"]
    assert "15 March" not in out["transcript"]
    assert "15 March" not in out["call_summary"]
    assert any(e.startswith("greeting_brand:") for e in edits)

    # Zero ungrounded IDs, amounts, or dates after augmentation!
    flags = check_quality_flags(
        out["transcript"],
        {
            "Call Summary": out["call_summary"],
            "Action Taken": out["action_taken"],
            "Next Steps": out["next_steps"],
        },
    )
    assert not flags.ungrounded_ids, flags.ungrounded_ids
    assert not flags.ungrounded_amounts, flags.ungrounded_amounts
    assert not flags.ungrounded_dates, flags.ungrounded_dates
    # Brand name must never be doubled (e.g. "MetroCare MetroCare Insurance").
    assert "MetroCare MetroCare" not in out["transcript"]
    assert "Insurance Insurance" not in out["transcript"]
