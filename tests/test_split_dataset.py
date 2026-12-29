"""Tests for scripts/split_dataset.py (problem-level grouping)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import split_dataset as sd  # noqa: E402


def _rec(sid: str, domain: str, sc_key: str, status: str = "Resolved", text: str = "") -> dict:
    return {
        "sample_id": sid,
        "domain": domain,
        "scenario_key": sc_key,
        "language": "english",
        "call_status": status,
        "customer_sentiment": "Neutral",
        "transcript": text or f"Agent: Hi {sc_key}\nCustomer: unique story alpha beta gamma {sid}",
    }


def test_problem_key_groups_all_diverse_variants() -> None:
    keys = [
        sd.problem_key_for_record(_rec("1", "telecom", "div_tel_01_res_1")),
        sd.problem_key_for_record(_rec("2", "telecom", "div_tel_01_pen_2")),
        sd.problem_key_for_record(_rec("3", "telecom", "div_tel_01_esc_1")),
    ]
    assert keys == ["div_tel_01", "div_tel_01", "div_tel_01"]
    assert sd.problem_key_for_record(_rec("4", "banking", "bnk_atm_cash_fail")) == "bnk_atm_cash_fail"


def test_split_by_problem_keeps_all_status_variants_together() -> None:
    rows = []
    for d in ("telecom", "banking"):
        for p in range(1, 11):
            for st_tag, st in (("res", "Resolved"), ("pen", "Pending"), ("esc", "Escalated")):
                for o in (1, 2):
                    sc_key = f"div_{d[:3]}_{p:02d}_{st_tag}_{o}"
                    rows.append(_rec(f"{sc_key}_c", d, sc_key, status=st))
    tr, va, te = sd.split_by_problem(rows, val_ratio=0.2, test_ratio=0.2, seed=7)
    assert len(tr) + len(va) + len(te) == len(rows)
    rep = sd.check_cross_split_duplicates(tr, va, te, threshold=0.5)
    assert rep["problem_overlap_count"] == 0
    assert rep["scenario_overlap_count"] == 0
    assert rep["exact_cross_split_dups"] == 0
    # Every problem in val has all 6 variants inside val
    from collections import Counter
    va_counts = Counter(sd.problem_key_for_record(r) for r in va)
    assert all(c == 6 for c in va_counts.values())


def test_near_duplicate_checker_catches_cross_split_clone() -> None:
    shared = (
        "Agent: Hello welcome to gas support how may I help you today\n"
        "Customer: My LPG cylinder booking gas-101 has not arrived since last Tuesday and money was deducted"
    )
    tr = [_rec("t1", "telecom", "sc_a", text=shared)]
    va = [_rec("v1", "telecom", "sc_b", text=shared + " please check")]
    te = [_rec("e1", "telecom", "sc_c", text="Agent: Completely different electricity meter reading issue\nCustomer: High bill warning")]
    rep = sd.check_cross_split_duplicates(tr, va, te, shingle_k=5, threshold=0.5)
    assert rep["problem_overlap_count"] == 0
    assert rep["near_dup_count"] >= 1
    assert rep["max_cross_split_jaccard"] > 0.7
