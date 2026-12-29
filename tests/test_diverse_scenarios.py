"""Tests for scripts/generate_diverse_scenarios.py."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import generate_diverse_scenarios as gds  # noqa: E402


def test_diverse_scenarios_count_and_balance() -> None:
    scenarios = gds.build_diverse_scenarios()
    assert len(scenarios) == 420
    assert len({s["scenario_key"] for s in scenarios}) == 420
    assert Counter(s["domain"] for s in scenarios) == {
        "banking": 84,
        "broadband": 84,
        "e-commerce": 84,
        "insurance": 84,
        "telecom": 84,
    }
    assert set(Counter(s["call_status"] for s in scenarios)) == {"Resolved", "Pending", "Escalated"}
    assert set(Counter(s["customer_sentiment"] for s in scenarios)) == {"Positive", "Neutral", "Negative"}


def test_diverse_specs_10_per_scenario_and_interleaved() -> None:
    scenarios = gds.build_diverse_scenarios()
    specs = gds.build_diverse_specs(scenarios, calls_per_scenario=10, batch_size=10)
    assert len(specs) == 4_200
    assert Counter(s.language for s in specs) == {"english": 1260, "hindi": 1260, "hinglish": 1680}
    # First 420 specs hit all 420 distinct scenarios before repeating!
    assert len({s.scenario_key for s in specs[:420]}) == 420
    assert len({s.primary_id for s in specs}) == 4_200


def test_outcomes_by_status_have_no_leaked_instruction_templates() -> None:
    import generate_data as gd

    for status, entries in gds.OUTCOMES_BY_STATUS.items():
        for outcome, hint, _sent in entries:
            fake = {
                "call_summary": outcome,
                "customer_issue": "Test issue",
                "action_taken": outcome,
                "resolution": "Not yet resolved" if status != "Resolved" else "Fixed.",
                "next_steps": hint,
            }
            leaks = gd.find_instruction_leaks(fake)
            assert not leaks, f"OUTCOMES_BY_STATUS[{status!r}] contains leak(s): {leaks}"
