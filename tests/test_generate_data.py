"""Tests for scripts/generate_data.py (no real network calls)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import generate_data as gd  # noqa: E402


def make_valid_item(spec: gd.CallSpec) -> dict[str, str]:
    if spec.language == "hindi":
        transcript = (
            "Agent: नमस्ते, कॉल सेंटर में आपका स्वागत है। मैं आपकी कैसे मदद कर सकता हूँ?\n"
            "Customer: हाँ जी, मेरा मतलब है, अ... मेरा इशू अभी ठीक नहीं हुआ।\n"
            "Agent: ठीक है, एक सेकंड, मैं चेक कर रहा हूँ।\n"
            "Customer: जी धन्यवाद।"
        )
    else:
        transcript = (
            "Agent: Hello, thanks for calling support. How can I help you?\n"
            "Customer: Uh yeah, actually my issue-- sorry, it's still happening.\n"
            "Agent: Sure, one second while I check your account details.\n"
            "Customer: Okay, thanks."
        )
    return {
        "sample_id": spec.sample_id,
        "domain": spec.domain,
        "language": spec.language,
        "scenario": spec.scenario,
        "transcript": transcript,
        "call_summary": "The customer called regarding an account issue. The agent checked the account details.",
        "customer_issue": spec.scenario,
        "action_taken": "Checked account details and guided the customer.",
        "resolution": "Resolved on the call." if spec.call_status == "Resolved" else "Not yet resolved",
        "next_steps": "None" if spec.call_status == "Resolved" else "Await update from the team.",
        "customer_sentiment": spec.customer_sentiment,
        "call_status": spec.call_status,
    }


def test_review_plan_covers_all_requirements() -> None:
    specs = gd.build_review_specs(batch_size=10)
    assert len(specs) == 20
    assert len(gd.chunk_specs(specs, 10)) == 2
    assert set(Counter(s.domain for s in specs)) == set(gd.DOMAINS)
    assert set(Counter(s.language for s in specs)) == set(gd.LANGUAGES)
    assert Counter(s.language for s in specs) == {"english": 6, "hindi": 6, "hinglish": 8}
    assert set(Counter(s.call_status for s in specs)) == {"Resolved", "Pending", "Escalated"}
    assert set(Counter(s.customer_sentiment for s in specs)) == {"Positive", "Neutral", "Negative"}
    assert set(Counter(s.length_bucket for s in specs)) == set(gd.LENGTH_BUCKETS)
    # At least 60% require noise (fillers, interruptions, self-corrections, ASR errors).
    assert sum(1 for s in specs if s.include_noise) >= 12
    # Mix of full fake IDs and masked IDs.
    assert any(s.use_full_fake_id for s in specs)
    assert any(not s.use_full_fake_id for s in specs)
    assert gd.DEFAULT_TIMEOUT_SECONDS == 300.0
    assert gd.MAX_ALLOWED_WORKERS == 3


def test_run_generation_saves_per_batch_and_resumes(tmp_path: Path) -> None:
    out = tmp_path / "review_20.jsonl"
    specs = gd.build_review_specs()
    calls: list[int] = []

    def fake_caller(api_key: str, model: str, prompt: str):
        calls.append(len(calls) + 1)
        assert api_key == "fake-key"
        assert model == "gemini-3.1-flash-lite"
        batch_idx = len(calls) - 1
        batch = specs[batch_idx * 5 : (batch_idx + 1) * 5]
        # Fail with daily quota on batch 2 to verify batch 1 is persisted and resumable.
        if batch_idx == 1:
            raise gd.QuotaExhaustedError("GenerateRequestsPerDay exceeded")
        return (
            [make_valid_item(s) for s in batch],
            {},
            {"prompt_tokens": 500, "output_tokens": 1000, "thoughts_tokens": 0, "total_tokens": 1500},
        )

    code1 = gd.run_generation(
        specs=specs,
        output_path=out,
        api_key="fake-key",
        batch_size=5,
        min_interval_seconds=0.0,
        max_workers=1,
        caller=fake_caller,
        sleeper=lambda _: None,
    )
    assert code1 == gd.EXIT_QUOTA_STOP
    saved_after_stop = gd.load_existing_records(out)
    assert len(saved_after_stop) == 5
    assert [r["sample_id"] for r in saved_after_stop] == [s.sample_id for s in specs[:5]]

    resumed_calls = 0

    def resume_caller(api_key: str, model: str, prompt: str):
        nonlocal resumed_calls
        start = 5 + resumed_calls * 5
        resumed_calls += 1
        batch = specs[start : start + 5]
        return (
            [make_valid_item(s) for s in batch],
            {},
            {"prompt_tokens": 500, "output_tokens": 1000, "thoughts_tokens": 0, "total_tokens": 1500},
        )

    code2 = gd.run_generation(
        specs=specs,
        output_path=out,
        api_key="fake-key",
        batch_size=5,
        min_interval_seconds=0.0,
        max_workers=1,
        caller=resume_caller,
        sleeper=lambda _: None,
    )
    assert code2 == gd.EXIT_OK
    assert resumed_calls == 3
    final_records = gd.load_existing_records(out)
    assert len(final_records) == 20


def test_validate_record_requires_devanagari_for_hindi() -> None:
    spec = gd.CallSpec(
        sample_id="t1",
        batch_id=1,
        domain="banking",
        language="hindi",
        call_status="Resolved",
        customer_sentiment="Positive",
        length_bucket="short",
        scenario="Balance check",
    )
    item = make_valid_item(spec)
    item["transcript"] = (
        "Agent: Namaste, kaise madad karu?\n"
        "Customer: Balance check karna hai.\n"
        "Agent: Ho gaya.\n"
        "Customer: Dhanyavad."
    )
    errs = gd.validate_record(item, expected=spec)
    assert any("Devanagari" in e for e in errs)


def test_load_env_file_and_resolve_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nGEMINI_API_KEY=\n", encoding="utf-8")
    assert gd.resolve_api_key(env_file) is None

    env_file.write_text('GEMINI_API_KEY="test-local-value"\n', encoding="utf-8")
    assert gd.resolve_api_key(env_file) == "test-local-value"


def test_format_usage_summary_estimates_days() -> None:
    text = gd.format_usage_summary(
        usage_totals={
            "prompt_tokens": 4_000,
            "output_tokens": 20_000,
            "thoughts_tokens": 0,
            "total_tokens": 24_000,
        },
        requests_made=4,
        calls_per_request=5,
        target_calls=6_000,
        rpd=500,
        rpm=15,
        tpm=250_000,
    )
    assert "Total tokens:    24,000" in text
    assert "1,200 requests" in text
    assert "2.40 days" in text


def test_flag_record_detects_otp_ask_and_ignores_warning() -> None:
    bad = {
        "transcript": (
            "Agent: Please share the OTP sent to your phone right now.\n"
            "Customer: Okay, it is 123456.\n"
            "Agent: Thanks, verified.\n"
            "Customer: Bye."
        ),
        "action_taken": "Verified customer.",
        "resolution": "Completed.",
        "call_status": "Resolved",
    }
    flags = gd.flag_record_for_review(bad)
    assert any("OTP/PIN/password" in f for f in flags)

    good = {
        "transcript": (
            "Agent: Please never share your OTP with anyone. You can enter it in the app yourself.\n"
            "Customer: Okay, done on my side.\n"
            "Agent: Great, your limit is active now.\n"
            "Customer: Thanks."
        ),
        "action_taken": "Guided customer to verify in app.",
        "resolution": "Limit active.",
        "call_status": "Resolved",
    }
    assert gd.flag_record_for_review(good) == []


def test_flag_record_detects_status_mismatches() -> None:
    pending_handover = {
        "transcript": (
            "Agent: I have raised an escalation to our courier partner.\n"
            "Customer: Okay, let me know.\n"
            "Agent: They will update you tomorrow.\n"
            "Customer: Thanks."
        ),
        "action_taken": "Raised escalation ticket to courier partner.",
        "resolution": "Not yet resolved",
        "call_status": "Pending",
    }
    flags = gd.flag_record_for_review(pending_handover)
    assert any("'Pending'" in f for f in flags)

    escalated_no_handover = {
        "transcript": (
            "Agent: I kept your ticket open and will check again tomorrow.\n"
            "Customer: Okay, please call me back.\n"
            "Agent: Sure, I will call tomorrow.\n"
            "Customer: Thanks."
        ),
        "action_taken": "Kept ticket open.",
        "resolution": "Not yet resolved",
        "call_status": "Escalated",
    }
    flags2 = gd.flag_record_for_review(escalated_no_handover)
    assert any("'Escalated'" in f for f in flags2)

    resolved_unresolved = {
        "transcript": "Agent: Hello.\nCustomer: Hi.\nAgent: Fixed.\nCustomer: Bye.",
        "action_taken": "Checked issue.",
        "resolution": "Not yet resolved",
        "call_status": "Resolved",
    }
    flags3 = gd.flag_record_for_review(resolved_unresolved)
    assert any("'Resolved'" in f for f in flags3)


def test_run_generation_rejects_over_3_workers(tmp_path: Path) -> None:
    code = gd.run_generation(
        specs=gd.build_review_specs(batch_size=10),
        output_path=tmp_path / "x.jsonl",
        api_key="fake",
        max_workers=4,
    )
    assert code == gd.EXIT_ERROR
