"""Tests for scripts/generate_data.py (no real network calls)."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import generate_data as gd  # noqa: E402


def make_valid_item(spec: gd.CallSpec) -> dict[str, str]:
    id_phrase = f"{spec.primary_id_kind} {spec.primary_id}"
    if spec.language == "hindi":
        transcript = (
            f"Agent: नमस्ते, मैं {spec.agent_name} बोल रहा हूँ। आपकी कैसे मदद कर सकता हूँ?\n"
            f"Customer: हाँ जी, मेरा {id_phrase} में दिक्कत आ रही है, नहीं चल रहा।\n"
            "Agent: ठीक है, एक सेकंड, मैं अभी चेक कर रहा हूँ। कृपया लाइन पर रहें।\n"
            "Customer: जी धन्यवाद।"
        )
    elif spec.language == "hinglish":
        transcript = (
            f"Agent: Hello, mera naam {spec.agent_name} hai. Bataiye kya problem aa rahi hai?\n"
            f"Customer: Haan ji, mera {id_phrase} abhi tak active nahi hua.\n"
            "Agent: Accha, ek second, main check kar raha hoon. Aap tension mat lo.\n"
            "Customer: Theek hai, jaldi dekh dijiye please."
        )
    else:
        transcript = (
            f"Agent: Hello, my name is {spec.agent_name}. How can I help you today?\n"
            f"Customer: Actually, my {id_phrase} is not working properly.\n"
            "Agent: Please hold on, I am going to check your details right now.\n"
            "Customer: Okay, thank you."
        )
    return {
        "sample_id": spec.sample_id,
        "domain": spec.domain,
        "language": spec.language,
        "scenario": spec.scenario,
        "transcript": transcript,
        "call_summary": f"Customer called regarding {id_phrase}. Agent checked the details.",
        "customer_issue": f"Issue reported with {id_phrase}.",
        "action_taken": "Agent checked the details on the call.",
        "resolution": "Resolved on the call." if spec.call_status == "Resolved" else "Not yet resolved",
        "next_steps": "None" if spec.call_status == "Resolved" else "Customer to await update.",
        "customer_sentiment": spec.customer_sentiment,
        "call_status": spec.call_status,
    }


def _load_v3_record(sample_id: str) -> dict:
    path = ROOT / "data" / "samples" / "review_20_v3.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        if obj["sample_id"] == sample_id:
            return obj
    raise AssertionError(f"Missing {sample_id} in review_20_v3.jsonl")


def test_review_v3_001_rejects_seeded_surname_in_notes() -> None:
    """Real regression test: review_v3_001 leaked 'Seema Kulkarni' into notes."""
    rec = _load_v3_record("review_v3_001")
    expected = gd.CallSpec(
        sample_id="review_v3_001",
        batch_id=1,
        domain="telecom",
        language="english",
        call_status="Resolved",
        customer_sentiment="Positive",
        length_bucket="short",
        scenario=rec["scenario"],
        agent_name="Varun",
        customer_name="Seema Kulkarni",
        primary_id="ACC-25264288",
        primary_id_kind="account",
        amount_inr=1850,
        event_date="10 January",
    )
    errs = gd.validate_record(rec, expected=expected)
    assert any("Seema" in e for e in errs)
    assert any("Kulkarni" in e for e in errs)
    assert any("Varun" in e for e in errs)


def test_review_v3_007_rejects_seeded_name_and_flags_stray_name() -> None:
    """Real regression test: review_v3_007 leaked 'Kiran Kapoor' and 'Gaurav' into notes."""
    rec = _load_v3_record("review_v3_007")
    expected = gd.CallSpec(
        sample_id="review_v3_007",
        batch_id=1,
        domain="banking",
        language="hinglish",
        call_status="Resolved",
        customer_sentiment="Positive",
        length_bucket="medium",
        scenario=rec["scenario"],
        agent_name="Gaurav",
        customer_name="Kiran Kapoor",
        primary_id="ACC-14333185",
        primary_id_kind="account",
        amount_inr=18500,
        event_date="13 September",
    )
    errs = gd.validate_record(rec, expected=expected)
    assert any("Kiran" in e for e in errs)
    assert any("Kapoor" in e for e in errs)
    assert any("Gaurav" in e for e in errs)
    # Without expected, flag_record_for_review still spots the stray names from the pools.
    flags = gd.flag_record_for_review(rec)
    assert any("personal name" in f for f in flags)


def test_rejects_ungrounded_id_amount_and_date_in_notes() -> None:
    spec = gd.CallSpec(
        sample_id="g1", batch_id=1, domain="banking", language="english",
        call_status="Resolved", customer_sentiment="Neutral", length_bucket="short",
        scenario="Statement resend", agent_name="Karan", customer_name="Ritu Joshi",
        primary_id="ACC-11223344", primary_id_kind="account",
    )
    item = make_valid_item(spec)
    item["call_summary"] = "Customer paid 9999 INR on 5 March for account ACC-99998888."
    errs = gd.validate_record(item, expected=spec)
    assert any("ACC-99998888" in e for e in errs)
    assert any("9999" in e for e in errs)
    assert any("5 mar" in e for e in errs)


def test_full_specs_exact_language_split_and_relevant_entities() -> None:
    specs = gd.build_full_specs(target_calls=5_000, batch_size=10)
    assert len(specs) == 5_000
    assert Counter(s.language for s in specs) == {"english": 1500, "hindi": 1500, "hinglish": 2000}
    assert set(Counter(s.domain for s in specs)) == set(gd.DOMAINS)
    assert sum(1 for s in specs if s.include_noise) >= 3_000
    # Scenarios without amount/date relevance must not receive them.
    no_amt_specs = [s for s in specs if s.scenario_key == "tel_dnd_activate"]
    assert no_amt_specs and all(s.amount_inr is None and s.event_date is None for s in no_amt_specs)


def test_test10_v4_plan_unique_and_balanced() -> None:
    specs = gd.build_test10_v4_specs()
    assert len(specs) == 10
    assert len({s.primary_id for s in specs}) == 10
    assert len({s.agent_name for s in specs}) == 10
    assert len({s.customer_name for s in specs}) == 10
    assert Counter(s.language for s in specs) == {"english": 3, "hindi": 3, "hinglish": 4}
    assert set(Counter(s.domain for s in specs)) == set(gd.DOMAINS)
    assert set(Counter(s.call_status for s in specs)) == {"Resolved", "Pending", "Escalated"}


def test_run_generation_saves_per_batch_resumes_and_respects_max_calls(tmp_path: Path) -> None:
    out = tmp_path / "full.jsonl"
    specs = gd.build_full_specs(target_calls=40, batch_size=10)
    seen_batches: list[int] = []

    def fake_caller(api_key: str, model: str, prompt: str):
        seen_batches.append(len(seen_batches) + 1)
        idx = len(seen_batches) - 1
        batch = specs[idx * 10 : (idx + 1) * 10]
        if idx == 1:
            raise gd.QuotaExhaustedError("GenerateRequestsPerDay exceeded")
        return (
            [make_valid_item(s) for s in batch],
            {},
            {"prompt_tokens": 500, "output_tokens": 1000, "thoughts_tokens": 0, "total_tokens": 1500},
        )

    code1 = gd.run_generation(
        specs=specs, output_path=out, api_key="fake", batch_size=10,
        min_interval_seconds=0.0, max_workers=1, max_calls=20,
        caller=fake_caller, sleeper=lambda _: None,
    )
    assert code1 == gd.EXIT_QUOTA_STOP
    assert len(gd.load_existing_records(out)) == 10

    def resume_caller(api_key: str, model: str, prompt: str):
        batch = specs[10:20]
        return (
            [make_valid_item(s) for s in batch],
            {},
            {"prompt_tokens": 500, "output_tokens": 1000, "thoughts_tokens": 0, "total_tokens": 1500},
        )

    code2 = gd.run_generation(
        specs=specs, output_path=out, api_key="fake", batch_size=10,
        min_interval_seconds=0.0, max_workers=1, max_calls=20,
        caller=resume_caller, sleeper=lambda _: None,
    )
    assert code2 == gd.EXIT_OK
    assert len(gd.load_existing_records(out)) == 20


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
    for protected in ("Ananya", "Sandeep Verma", "ACC-51903824", "4280", "17 February", " not ", "Agent:", "Customer:"):
        assert protected in noisy


def test_flag_record_detects_otp_ask_and_logistics_handover() -> None:
    bad_otp = {
        "transcript": "Agent: Please share the OTP sent to your phone.\nCustomer: 123456.\nAgent: Ok.\nCustomer: Bye.",
        "action_taken": "Verified.", "resolution": "Done.", "call_status": "Resolved",
    }
    assert any("OTP/PIN/password" in f for f in gd.flag_record_for_review(bad_otp))

    good_otp = {
        "transcript": "Agent: Please never share your OTP with anyone. Enter it in the app yourself.\nCustomer: Done.\nAgent: Great.\nCustomer: Thanks.",
        "action_taken": "Guided customer.", "resolution": "Active.", "call_status": "Resolved",
    }
    assert gd.flag_record_for_review(good_otp) == []

    logistics_pending = {
        "transcript": "Agent: I created a ticket for our logistics team.\nCustomer: Okay.\nAgent: They will update.\nCustomer: Bye.",
        "action_taken": "Created ticket for logistics team.", "resolution": "Not yet resolved", "call_status": "Pending",
    }
    assert any("'Pending'" in f for f in gd.flag_record_for_review(logistics_pending))


def test_run_generation_rejects_over_3_workers(tmp_path: Path) -> None:
    assert gd.run_generation(
        specs=gd.build_test10_v4_specs(), output_path=tmp_path / "x.jsonl", api_key="fake", max_workers=4,
    ) == gd.EXIT_ERROR


def test_validate_record_rejects_instruction_text_in_notes() -> None:
    rec = {
        "sample_id": "dv_99999",
        "domain": "banking",
        "language": "english",
        "scenario": "Test scenario",
        "transcript": (
            "Agent: Hello, I see your account ACC-12345678 needs verification.\n"
            "Customer: Okay, what should I send?\n"
            "Agent: Please upload your PAN card in the official app.\n"
            "Customer: Sure, I will upload it today."
        ),
        "call_summary": "Customer inquired about account ACC-12345678. Agent requested a PAN card upload.",
        "customer_issue": "Verification required for account ACC-12345678.",
        "action_taken": "Agent requested a PAN card upload in the official app.",
        "resolution": "Not yet resolved",
        "next_steps": "Customer to submit the requested detail/document; same agent keeps ticket open.",
        "customer_sentiment": "Neutral",
        "call_status": "Pending",
    }
    errors = gd.validate_record(rec)
    assert any("leaked scenario instruction text" in e for e in errors)
    assert any("same agent" in e for e in errors)
    assert any("detail/document" in e for e in errors)

    # Clean rewrite passes.
    clean = dict(rec, next_steps="Customer to upload PAN card in the official app.")
    assert not any("leaked scenario instruction text" in e for e in gd.validate_record(clean))
