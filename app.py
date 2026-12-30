"""CallScribe offline Streamlit web app.

Main view (visible immediately without clicking):
  "AI summary (fine-tuned mT5-small) - verify before saving"

Directly below:
  "Check against the call" — rule-based verbatim extracted IDs, phone numbers,
  amounts, dates, timelines, quoted customer/agent turns, rule-based status and
  sentiment hints ("please confirm"), and automated mismatch warnings comparing
  the AI summary against the transcript.

100% offline (CPU-only CTranslate2 int8 + pure Python rules, zero network calls).
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from callscribe.extractive import summarize_extractive  # noqa: E402
from callscribe.inference import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    MAX_MODEL_BYTES,
    CallScribeSummarizer,
    measure_model_bytes,
)

MODEL_DIR = ROOT / DEFAULT_MODEL_DIR

st.set_page_config(page_title="CallScribe — Offline Call Summarizer", page_icon="📝", layout="centered")


@st.cache_resource(show_spinner="Loading offline CTranslate2 int8 model...")
def load_summarizer() -> CallScribeSummarizer:
    return CallScribeSummarizer(model_dir=MODEL_DIR)


def _status_badge(status: str) -> str:
    colors = {"Resolved": "green", "Pending": "orange", "Escalated": "red"}
    return f":{colors.get(status, 'gray')}[**{status or 'Unknown'}**]"


def _sentiment_badge(sentiment: str) -> str:
    colors = {"Positive": "green", "Neutral": "blue", "Negative": "red"}
    return f":{colors.get(sentiment, 'gray')}[**{sentiment or 'Unknown'}**]"


st.title("CallScribe")
st.caption(
    "Offline call center summarizer for **English, Hindi (Devanagari), and Hinglish** calls "
    "(CPU-only CTranslate2 `int8`, zero network calls)."
)

model_available = (MODEL_DIR / "model.bin").exists()
model_size_mb = (measure_model_bytes(MODEL_DIR) / 1_000_000) if model_available else 0.0
limit_mb = MAX_MODEL_BYTES / 1_000_000

meta_c1, meta_c2, meta_c3 = st.columns(3)
meta_c1.metric("Model Size", f"{model_size_mb:.2f} MB" if model_available else "Missing", f"Limit < {limit_mb:.0f} MB")
meta_c2.metric("Runtime", "CPU int8", "100% Offline")
meta_c3.metric("Output Fields", "5 Fields", "English")

st.divider()

mode_label = st.radio(
    "Decoding Mode",
    options=("Beam 4 (no penalty — recommended)", "Greedy (fastest)"),
    horizontal=True,
)
mode_key = "beam4_no_penalty" if mode_label.startswith("Beam 4") else "greedy"

uploaded = st.file_uploader("Upload transcript (.txt)", type=["txt"])
default_text = ""
if uploaded is not None:
    default_text = uploaded.read().decode("utf-8", errors="replace")

transcript = st.text_area(
    "Or paste call transcript (Agent / Customer turns)",
    value=default_text,
    height=220,
    placeholder=(
        "Agent: Hello, how can I help you today?\n"
        "Customer: My order ORD-12345678 expected on 12 May has not arrived yet.\n"
        "Agent: I am checking that now..."
    ),
)

if transcript.strip():
    t0 = time.perf_counter()
    ext = summarize_extractive(transcript)
    ext_ms = (time.perf_counter() - t0) * 1000.0

    # 1. Main summary: fine-tuned mT5-small (visible immediately without clicking)
    st.subheader("AI summary (fine-tuned mT5-small) - verify before saving")
    ai_result = None
    if not model_available:
        st.warning(f"Local model weights not found at `{MODEL_DIR}`.")
    else:
        summarizer = load_summarizer()
        with st.spinner("Generating AI summary on CPU..."):
            ai_result = summarizer.summarize(transcript, mode=mode_key)

        r_c1, r_c2, r_c3 = st.columns(3)
        r_c1.markdown(f"**Call Status:** {_status_badge(ai_result.fields.get('Call Status', ''))}")
        r_c2.markdown(f"**Customer Sentiment:** {_sentiment_badge(ai_result.fields.get('Customer Sentiment', ''))}")
        r_c3.metric("Latency", f"{ai_result.latency_ms:.0f} ms")

        st.markdown("**Call Summary**")
        st.write(ai_result.fields.get("Call Summary", "(not parsed)"))

        st.markdown("**Action Taken**")
        st.write(ai_result.fields.get("Action Taken", "(not parsed)"))

        st.markdown("**Next Steps**")
        st.write(ai_result.fields.get("Next Steps", "(not parsed)"))

        st.caption(
            f"Mode: `{ai_result.mode}` | Latency: `{ai_result.latency_ms:.1f} ms` | "
            f"Model folder: `{ai_result.model_size_bytes:,} bytes ({ai_result.model_size_mb:.3f} MB)`"
        )

    st.divider()

    # 2. Check against the call: rules-based verbatim extraction + mismatch warnings
    st.subheader("Check against the call")
    st.caption(f"Rule-based verbatim check from {ext.turns_parsed} turns ({ext_ms:.1f} ms) — nothing paraphrased or translated.")

    mismatch_warnings: list[str] = []
    if ai_result is not None:
        mismatch_warnings.extend(ai_result.flags.messages())
        ai_notes_joined = " ".join(
            ai_result.fields.get(k, "") for k in ("Call Summary", "Action Taken", "Next Steps")
        )
        missing_ids = [i for i in ext.details.ids if i not in ai_notes_joined]
        if missing_ids:
            mismatch_warnings.append(
                f"ID(s) from the call missing in AI summary: {', '.join(missing_ids)}"
            )
        ai_status = ai_result.fields.get("Call Status", "")
        if ai_status and ai_status != ext.suggested_status:
            mismatch_warnings.append(
                f"Status mismatch: AI says **{ai_status}**, rules suggest **{ext.suggested_status}** (please confirm)."
            )
        ai_sent = ai_result.fields.get("Customer Sentiment", "")
        if ai_sent and ai_sent != ext.suggested_sentiment:
            mismatch_warnings.append(
                f"Sentiment mismatch: AI says **{ai_sent}**, rules suggest **{ext.suggested_sentiment}** (please confirm)."
            )

    if mismatch_warnings:
        st.warning(
            "**Mismatch warnings — check carefully before saving:**\n\n"
            + "\n".join(f"- {m}" for m in mismatch_warnings)
        )
    elif ai_result is not None:
        st.success("No ID, amount, date, loop, status, or sentiment mismatches flagged.")

    d = ext.details
    st.markdown("**Extracted details (verbatim)**")
    detail_rows = [
        ("IDs / References", d.ids),
        ("Phone Numbers", d.phone_numbers),
        ("Amounts", d.amounts),
        ("Dates", d.dates),
        ("Timelines", d.timelines),
    ]
    any_detail = False
    for label, vals in detail_rows:
        if vals:
            any_detail = True
            st.markdown(f"- **{label}:** " + ", ".join(f"`{v}`" for v in vals))
    if not any_detail:
        st.write("No IDs, phone numbers, amounts, dates, or timelines detected.")

    s_c1, s_c2 = st.columns(2)
    s_c1.markdown(
        f"**Rule-suggested status (please confirm):** {_status_badge(ext.suggested_status)}\n\n"
        f"<small>{ext.status_reason}</small>",
        unsafe_allow_html=True,
    )
    s_c2.markdown(
        f"**Rule-suggested sentiment (please confirm):** {_sentiment_badge(ext.suggested_sentiment)}\n\n"
        f"<small>{ext.sentiment_reason}</small>",
        unsafe_allow_html=True,
    )

    st.markdown("**Quoted Customer issue turns**")
    if ext.customer_issue_quotes:
        for q in ext.customer_issue_quotes:
            st.markdown(f"> **Customer:** {q}")
    else:
        st.info("No Customer problem turns detected. Check that turns start with `Customer:`.")

    st.markdown("**Quoted Agent actions and next steps**")
    if ext.action_next_step_quotes:
        for q in ext.action_next_step_quotes:
            st.markdown(f"> **Agent:** {q}")
    else:
        st.info("No Agent action, promise, or timeline turns detected.")

    if ai_result is not None:
        with st.expander("Raw AI output", expanded=False):
            st.text(ai_result.truncated_text)
