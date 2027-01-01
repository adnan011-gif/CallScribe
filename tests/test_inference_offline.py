"""Offline inference and grounding-flag tests for src/callscribe/inference.py."""

from __future__ import annotations

import ast
from pathlib import Path
import socket
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from callscribe.inference import (  # noqa: E402
    CallScribeSummarizer,
    check_quality_flags,
    parse_five_fields,
    truncate_after_status,
)
from callscribe.schema import OUTPUT_FIELDS  # noqa: E402


def test_app_py_has_valid_python_syntax_and_no_network_libs() -> None:
    app_path = ROOT / "app.py"
    source = app_path.read_text(encoding="utf-8")
    ast.parse(source, filename="app.py")
    for forbidden in ("requests", "urllib", "httpx", "torch", "transformers", "genai"):
        assert f"import {forbidden}" not in source
        assert f"from {forbidden}" not in source


def test_truncate_after_status_and_parse_five_fields() -> None:
    raw = (
        "Call Summary: Customer reported delay on order ORD-12345678. "
        "Agent escalated ticket TKT-98765432 to logistics. "
        "Action Taken: Created ticket TKT-98765432 and handed it to logistics team. "
        "Next Steps: Logistics team to update within 48 hours. "
        "Customer Sentiment: Negative "
        "Call Status: Escalated trailing junk words that must be stripped"
    )
    truncated = truncate_after_status(raw)
    assert truncated.endswith("Call Status: Escalated")
    parsed = parse_five_fields(truncated)
    assert list(parsed.keys()) == list(OUTPUT_FIELDS)
    assert parsed["Call Status"] == "Escalated"
    assert parsed["Customer Sentiment"] == "Negative"


def test_flags_ungrounded_id_amount_and_date() -> None:
    tx = (
        "Agent: Hello, I see your account ACC-11223344.\n"
        "Customer: Yes, 1,200 INR was deducted on 15 मार्च.\n"
        "Agent: I am checking this for you."
    )
    parsed = {
        "Call Summary": "Customer disputed ₹9,999 deducted on 22 April for account ACC-99998888.",
        "Action Taken": "Checked account ACC-11223344 for ₹1200 on 15 March.",
        "Next Steps": "Agent to follow up.",
        "Customer Sentiment": "Negative",
        "Call Status": "Pending",
    }
    flags = check_quality_flags(tx, parsed)
    assert flags.has_warnings
    assert flags.ungrounded_ids == ["ACC-99998888"]
    assert flags.ungrounded_amounts == ["9999"]
    assert flags.ungrounded_dates == ["22 Apr"]
    assert flags.repeated_phrases == []


def test_flags_alphanumeric_hallucinated_ids_like_tkt784521() -> None:
    tx = (
        "Customer: The transaction ID is TXN784521.\n"
        "Agent: Your complaint reference number is CMP90812."
    )
    parsed = {
        "Call Summary": "Customer reported transaction issue; ticket TKT784521 created.",
        "Action Taken": "Created ticket TKT784521.",
        "Next Steps": "Await update.",
        "Customer Sentiment": "Neutral",
        "Call Status": "Pending",
    }
    flags = check_quality_flags(tx, parsed)
    assert flags.ungrounded_ids == ["TKT784521"]


def test_flags_multi_hyphen_hallucinated_ids_like_t_sr_2044() -> None:
    tx = (
        "Customer: My booking reference is TE-660291.\n"
        "Agent: I raised a request with our ticketing team under TE-SR-2044."
    )
    bad = {
        "Call Summary": "Customer requested a correction for TE-660291. Ticket T-SR-2044 created.",
        "Action Taken": "Agent created ticket T-SR-2044 and escalated to ticketing team.",
        "Next Steps": "Ticketing team to reply within 24 hours.",
        "Customer Sentiment": "Neutral",
        "Call Status": "Escalated",
    }
    flags_bad = check_quality_flags(tx, bad)
    assert flags_bad.ungrounded_ids == ["T-SR-2044"]

    good = {
        "Call Summary": "Customer requested a correction for TE-660291. Ticket TE-SR-2044 created.",
        "Action Taken": "Agent created ticket TE-SR-2044 and escalated to ticketing team.",
        "Next Steps": "Ticketing team to reply within 24 hours.",
        "Customer Sentiment": "Neutral",
        "Call Status": "Escalated",
    }
    assert check_quality_flags(tx, good).ungrounded_ids == []

    # Also verify 3-digit multi-hyphen IDs like LL-INC-318 are matched properly.
    tx_inc = "Agent: Incident reference is LL-INC-318."
    bad_inc = {
        "Call Summary": "Reported incident LL-INC-319.",
        "Action Taken": "Logged ticket.",
        "Next Steps": "Follow up.",
        "Customer Sentiment": "Negative",
        "Call Status": "Pending",
    }
    assert check_quality_flags(tx_inc, bad_inc).ungrounded_ids == ["LL-INC-319"]


def test_grounding_accepts_exact_entities_and_hindi_dates() -> None:
    tx = (
        "Agent: नमस्ते, आपका अकाउंट ACC-11223344 है।\n"
        "Customer: हाँ, 15 मार्च को 1,500 रुपये कटे हैं।\n"
        "Agent: मैंने टिकट TKT-55667788 बना दिया है।"
    )
    parsed = {
        "Call Summary": "Customer disputed 1500 INR deducted on 15 March for account ACC-11223344.",
        "Action Taken": "Agent created ticket TKT-55667788 for account ACC-11223344.",
        "Next Steps": "Customer to await update on ticket TKT-55667788.",
        "Customer Sentiment": "Neutral",
        "Call Status": "Pending",
    }
    flags = check_quality_flags(tx, parsed)
    assert not flags.has_warnings, flags.messages()


def test_flags_within_field_loop_but_ignores_cross_field_reuse() -> None:
    tx = "Agent: Please upload PAN card via the app.\nCustomer: Okay."
    cross_field_ok = {
        "Call Summary": "Customer must upload a clear copy of their PAN card via the official app.",
        "Action Taken": "Agent asked the customer to upload a clear copy of their PAN card via the official app.",
        "Next Steps": "Customer to upload a clear copy of their PAN card via the official app.",
        "Customer Sentiment": "Neutral",
        "Call Status": "Pending",
    }
    assert not check_quality_flags(tx, cross_field_ok).has_warnings

    within_field_loop = {
        "Call Summary": (
            "Agent informed the customer that the KYC is pending because the KYC is pending "
            "because the KYC is pending because the PAN card is missing."
        ),
        "Action Taken": "Requested PAN card upload.",
        "Next Steps": "Customer to upload PAN card.",
        "Customer Sentiment": "Neutral",
        "Call Status": "Pending",
    }
    flags = check_quality_flags(tx, within_field_loop)
    assert flags.has_warnings
    assert len(flags.repeated_phrases) == 1
    assert "Call Summary" in flags.repeated_phrases[0]


def test_real_inference_runs_completely_offline_with_sockets_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir = ROOT / "models" / "final"
    if not (model_dir / "model.bin").exists():
        pytest.skip("models/final/model.bin not present locally")

    def _block_network(*args, **kwargs):
        raise RuntimeError("Network access attempted during offline CallScribe inference!")

    monkeypatch.setattr(socket, "socket", _block_network)
    monkeypatch.setattr(socket, "create_connection", _block_network)

    summarizer = CallScribeSummarizer(model_dir=model_dir)
    tx = (
        "Agent: Hello, how can I help you today?\n"
        "Customer: My order ORD-44556677 expected on 12 May has not been delivered.\n"
        "Agent: I have created ticket TKT-11223344 and handed it over to the logistics team. They will update you within 48 hours.\n"
        "Customer: Okay, thank you."
    )
    res = summarizer.summarize(tx, mode="beam4_no_penalty")
    assert res.model_size_bytes < 100_000_000
    assert res.latency_ms > 0
    assert list(res.fields.keys()) == list(OUTPUT_FIELDS)
    assert res.fields["Call Status"] in ("Resolved", "Pending", "Escalated")
    assert res.fields["Customer Sentiment"] in ("Positive", "Neutral", "Negative")
