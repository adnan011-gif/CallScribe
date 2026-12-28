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
            f"Agent: नमस्ते, मैं {spec.agent_name} बोल रहा हूँ। आपकी कैसे मदद कर सकता हूँ?\n"
            f"Customer: हाँ जी, मेरा {spec.primary_id_kind} {spec.primary_id} में दिक्कत आ रही है, नहीं चल रहा।\n"
            "Agent: ठीक है, एक सेकंड, मैं अभी चेक कर रहा हूँ। कृपया लाइन पर रहें।\n"
            "Customer: जी धन्यवाद।"
        )
    elif spec.language == "hinglish":
        transcript = (
            f"Agent: Hello, mera naam {spec.agent_name} hai. Bataiye kya problem aa rahi hai?\n"
            f"Customer: Haan ji, mera {spec.primary_id_kind} {spec.primary_id} abhi tak active nahi hua.\n"
            "Agent: Accha, ek second, main check kar raha hoon. Aap tension mat lo.\n"
            "Customer: Theek hai, jaldi dekh dijiye please."
        )
    else:
        transcript = (
            f"Agent: Hello, my name is {spec.agent_name}. How can I help you today?\n"
            f"Customer: Actually, my {spec.primary_id_kind} {spec.primary_id} is not working since {spec.event_date}.\n"
            "Agent: Please hold on, I am going to check your details right now.\n"
            "Customer: Okay, thank you."
        )
    return {
        "sample_id": spec.sample_id,
        "domain": spec.domain,
        "language": spec.language,
        "scenario": spec.scenario,
        "transcript": transcript,
        "call_summary": "The customer called regarding an issue. The agent checked the account details.",
        "customer_issue": spec.scenario,
        "action_taken": "Checked details on the call.",
        "resolution": "Resolved on the call." if spec.call_status == "Resolved" else "Not yet resolved",
        "next_steps": "None" if spec.call_status == "Resolved" else "Await update.",
        "customer_sentiment": spec.customer_sentiment,
        "call_status": spec.call_status,
    }


def test_review_plan_covers_all_requirements_and_unique_seeds() -> None:
    specs = gd.build_review_specs(batch_size=10)
    assert len(specs) == 20
    assert len(gd.chunk_specs(specs, 10)) == 2
    assert set(Counter(s.domain for s in specs)) == set(gd.DOMAINS)
    assert set(Counter(s.language for s in specs)) == set(gd.LANGUAGES)
    assert Counter(s.language for s in specs) == {"english": 6, "hindi": 6, "hinglish": 8}
    assert set(Counter(s.call_status for s in specs)) == {"Resolved", "Pending", "Escalated"}
    assert set(Counter(s.customer_sentiment for s in specs)) == {"Positive", "Neutral", "Negative"}
    assert set(Counter(s.length_bucket for s in specs)) == set(gd.LENGTH_BUCKETS)
    assert sum(1 for s in specs if s.include_noise) >= 12
    assert any(s.use_full_fake_id for s in specs)
    assert any(not s.use_full_fake_id for s in specs)
    assert len({s.primary_id for s in specs}) == 20
    assert len({s.agent_name for s in specs}) == 20
    assert len({s.customer_name for s in specs}) == 20
    for s in specs:
        if s.use_full_fake_id:
            expected_prefix = gd.DOMAIN_ID_PREFIX[s.domain][0] + "-"
            assert s.primary_id.startswith(expected_prefix)
        if s.ticket_id:
            assert s.ticket_id.startswith("TKT-")
    assert gd.DEFAULT_TIMEOUT_SECONDS == 300.0
    assert gd.MAX_ALLOWED_WORKERS == 3


def test_run_generation_saves_per_batch_and_resumes(tmp_path: Path) -> None:
    out = tmp_path / "review_20_v3.jsonl"
    specs = gd.build_review_specs(batch_size=5)
    calls: list[int] = []

    def fake_caller(api_key: str, model: str, prompt: str):
        calls.append(len(calls) + 1)
        assert api_key == "fake-key"
        assert model == "gemini-3.1-flash-lite"
        batch_idx = len(calls) - 1
        batch = specs[batch_idx * 5 : (batch_idx + 1) * 5]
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
    assert len(gd.load_existing_records(out)) == 20


def test_validate_record_hinglish_and_devanagari_and_id_types() -> None:
    hi_spec = gd.CallSpec(
        sample_id="t1", batch_id=1, domain="banking", language="hindi",
        call_status="Resolved", customer_sentiment="Positive", length_bucket="short",
        scenario="Balance check", agent_name="Karan", customer_name="Ritu Joshi",
        primary_id="ACC-12345678", primary_id_kind="account", amount_inr=500, event_date="3 March",
    )
    hi_item = make_valid_item(hi_spec)
    hi_item["transcript"] = (
        "Agent: Namaste, kaise madad karu?\nCustomer: Balance check karna hai.\n"
        "Agent: Ho gaya.\nCustomer: Dhanyavad."
    )
    assert any("Devanagari" in e for e in gd.validate_record(hi_item, expected=hi_spec))

    hing_spec = gd.CallSpec(
        sample_id="t2", batch_id=1, domain="e-commerce", language="hinglish",
        call_status="Pending", customer_sentiment="Neutral", length_bucket="short",
        scenario="Order check", agent_name="Meera", customer_name="Pankaj Gupta",
        primary_id="ORD-87654321", primary_id_kind="order", amount_inr=1200, event_date="5 May",
    )
    hing_item = make_valid_item(hing_spec)
    hing_item["transcript"] = (
        "Agent: Hello, thank you for calling support.\n"
        "Customer: My order is delayed since yesterday.\n"
        "Agent: I am checking the status right now.\n"
        "Customer: Okay, please update me soon."
    )
    errs = gd.validate_record(hing_item, expected=hing_spec)
    assert any("hinglish" in e for e in errs)

    bad_id = make_valid_item(hi_spec)
    bad_id["transcript"] = (
        "Agent: नमस्ते, account number TKT-12345678 है?\n"
        "Customer: हाँ जी, वही है।\n"
        "Agent: ठीक है, एक सेकंड।\n"
        "Customer: जी धन्यवाद।"
    )
    assert any("ID type mismatch" in e for e in gd.validate_record(bad_id, expected=hi_spec))


def test_inject_asr_noise_preserves_protected_tokens_and_negations() -> None:
    spec = gd.CallSpec(
        sample_id="asr_001", batch_id=1, domain="banking", language="english",
        call_status="Pending", customer_sentiment="Negative", length_bucket="short",
        scenario="Test", agent_name="Ananya", customer_name="Sandeep Verma",
        primary_id="ACC-51903824", primary_id_kind="account", amount_inr=4280, event_date="17 February",
    )
    tx = (
        "Agent: Hello, I am Ananya. Thank you for calling.\n"
        "Customer: My name is Sandeep Verma and account ACC-51903824 has not received 4280 INR since 17 February.\n"
        "Agent: Actually, I am going to check that right now. Please wait a second.\n"
        "Customer: Okay, please do not forget tomorrow."
    )
    noisy, changes = gd.inject_asr_noise(tx, spec, max_edits=3)
    assert changes
    assert noisy != tx
    for protected in ("Ananya", "Sandeep Verma", "ACC-51903824", "4280", "17 February", " not ", "not ", "Agent:", "Customer:"):
        assert protected in noisy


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
        usage_totals={"prompt_tokens": 4_000, "output_tokens": 20_000, "thoughts_tokens": 0, "total_tokens": 24_000},
        requests_made=4, calls_per_request=5, target_calls=6_000, rpd=500, rpm=15, tpm=250_000,
    )
    assert "Total tokens:    24,000" in text
    assert "1,200 requests" in text
    assert "2.40 days" in text


def test_flag_record_detects_otp_ask_and_logistics_handover() -> None:
    bad_otp = {
        "transcript": "Agent: Please share the OTP sent to your phone.\nCustomer: 123456.\nAgent: Ok.\nCustomer: Bye.",
        "action_taken": "Verified.",
        "resolution": "Done.",
        "call_status": "Resolved",
    }
    assert any("OTP/PIN/password" in f for f in gd.flag_record_for_review(bad_otp))

    good_otp = {
        "transcript": "Agent: Please never share your OTP with anyone. Enter it in the app yourself.\nCustomer: Done.\nAgent: Great.\nCustomer: Thanks.",
        "action_taken": "Guided customer.",
        "resolution": "Active.",
        "call_status": "Resolved",
    }
    assert gd.flag_record_for_review(good_otp) == []

    logistics_pending = {
        "transcript": "Agent: I created an internal follow-up ticket for our logistics team.\nCustomer: Okay.\nAgent: They will update.\nCustomer: Bye.",
        "action_taken": "Created ticket for logistics team.",
        "resolution": "Not yet resolved",
        "call_status": "Pending",
    }
    assert any("'Pending'" in f for f in gd.flag_record_for_review(logistics_pending))


def test_run_generation_rejects_over_3_workers(tmp_path: Path) -> None:
    assert (
        gd.run_generation(
            specs=gd.build_review_specs(batch_size=10),
            output_path=tmp_path / "x.jsonl",
            api_key="fake",
            max_workers=4,
        )
        == gd.EXIT_ERROR
    )
