"""Tests for scripts/split_dataset.py."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import split_dataset as sd  # noqa: E402


def _rec(sid: str, domain: str, sc_key: str, text: str) -> dict:
    return {
        "sample_id": sid,
        "domain": domain,
        "scenario_key": sc_key,
        "language": "english",
        "call_status": "Resolved",
        "transcript": text,
    }


def test_split_by_scenario_has_zero_overlap() -> None:
    rows = []
    for d in ("telecom", "banking"):
        for s in range(10):
            for i in range(3):
                rows.append(_rec(f"{d}_{s}_{i}", d, f"{d}_sc_{s}", f"Agent: Hi {d} {s} {i}\nCustomer: unique story alpha beta gamma delta {s} {i}"))
    tr, va, te = sd.split_by_scenario(rows, val_ratio=0.2, test_ratio=0.2, seed=7)
    assert len(tr) + len(va) + len(te) == len(rows)
    rep = sd.check_cross_split_duplicates(tr, va, te, threshold=0.5)
    assert rep["scenario_overlap_count"] == 0
    assert rep["exact_cross_split_dups"] == 0
    assert tr and va and te


def test_near_duplicate_checker_catches_cross_split_clone() -> None:
    shared = (
        "Agent: Hello welcome to gas support how may I help you today\n"
        "Customer: My LPG cylinder booking gas-101 has not arrived since last Tuesday and money was deducted"
    )
    tr = [_rec("t1", "telecom", "sc_a", shared)]
    va = [_rec("v1", "telecom", "sc_b", shared + " please check")]
    te = [_rec("e1", "telecom", "sc_c", "Agent: Completely different electricity meter reading issue\nCustomer: High bill warning")]
    rep = sd.check_cross_split_duplicates(tr, va, te, shingle_k=5, threshold=0.5)
    assert rep["scenario_overlap_count"] == 0
    assert rep["near_dup_count"] >= 1
    assert rep["max_cross_split_jaccard"] > 0.7
