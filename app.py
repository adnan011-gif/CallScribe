"""CallScribe offline Streamlit web app.

Default view: 100% offline extractive summary (verbatim quotes + extracted details
+ rule-based status/sentiment marked "please confirm"). Zero hallucinations, zero
paraphrasing, zero translation, zero network calls.

Optional collapsed section: "Experimental AI draft - often inaccurate" (runs the
local CTranslate2 int8 model on CPU only when explicitly expanded and clicked).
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
    "(default view quotes exact transcript lines — zero paraphrasing, zero network calls)."
)

model_available = (MODEL_DIR / "model.bin").exists()
model_size_mb = (measure_model_bytes(MODEL_DIR) / 1_000_000) if model_available else 0.0
limit_mb = MAX_MODEL_BYTES / 1_000_000

meta_c1, meta_c2, meta_c3 = st.columns(3)
meta_c1.metric("Default Mode", "Extractive", "Verbatim quotes")
meta_c2.metric("Network Calls", "0", "100% Offline")
meta_c3.metric(
    "Optional AI Model",
    f"{model_size_mb:.2f} MB" if model_available else "Missing",
    f"Limit < {limit_mb:.0f} MB",
)

st.divider()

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
        "Customer: My order SK789456 arrived wrong today.\n"
        "Agent: I have raised a replacement request. Pickup will happen within 2 days."
    ),
)

if transcript.strip():
    t0 = time.perf_counter()
    ext = summarize_extractive(transcript)
    ext_ms = (time.perf_counter() - t0) * 1000.0

    st.subheader("Extractive Summary (Verbatim)")
    st.caption(f"Parsed {ext.turns_parsed} turns in {ext_ms:.1f} ms — nothing paraphrased or translated.")

    s_c1, s_c2 = st.columns(2)
    s_c1.markdown(
        f"**Suggested Status (please confirm):** {_status_badge(ext.suggested_status)}\n\n"
        f"<small>{ext.status_reason}</small>",
        unsafe_allow_html=True,
    )
    s_c2.markdown(
        f"**Suggested Sentiment (please confirm):** {_sentiment_badge(ext.suggested_sentiment)}\n\n"
        f"<small>{ext.sentiment_reason}</small>",
        unsafe_allow_html=True,
    )

    st.markdown("### 1. Customer issue")
    if ext.customer_issue_quotes:
        for q in ext.customer_issue_quotes:
            st.markdown(f"> **Customer:** {q}")
    else:
        st.info("No Customer problem turns detected. Check that turns start with `Customer:`.")

    st.markdown("### 2. Actions and next steps")
    if ext.action_next_step_quotes:
        for q in ext.action_next_step_quotes:
            st.markdown(f"> **Agent:** {q}")
    else:
        st.info("No Agent action, promise, or timeline turns detected.")

    st.markdown("### 3. Details")
    d = ext.details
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

    st.divider()

    with st.expander("Experimental AI draft - often inaccurate", expanded=False):
        if not model_available:
            st.warning(f"Local model weights not found at `{MODEL_DIR}`.")
        else:
            st.caption(
                "Runs the pruned mT5-small CTranslate2 int8 model on CPU. "
                "The model can hallucinate details on unseen call types — always verify against the quotes above."
            )
            mode_label = st.radio(
                "Decoding Mode",
                options=("Beam 4 (no penalty)", "Greedy (fastest)"),
                horizontal=True,
                key="ai_mode",
            )
            mode_key = "beam4_no_penalty" if mode_label.startswith("Beam 4") else "greedy"

            if st.button("Generate Experimental AI draft", key="gen_ai_draft"):
                summarizer = load_summarizer()
                with st.spinner("Generating AI draft on CPU..."):
                    result = summarizer.summarize(transcript, mode=mode_key)

                r_c1, r_c2, r_c3 = st.columns(3)
                r_c1.markdown(f"**Call Status:** {_status_badge(result.fields.get('Call Status', ''))}")
                r_c2.markdown(f"**Customer Sentiment:** {_sentiment_badge(result.fields.get('Customer Sentiment', ''))}")
                r_c3.metric("Latency", f"{result.latency_ms:.0f} ms")

                st.markdown("**Call Summary**")
                st.write(result.fields.get("Call Summary", "(not parsed)"))
                st.markdown("**Action Taken**")
                st.write(result.fields.get("Action Taken", "(not parsed)"))
                st.markdown("**Next Steps**")
                st.write(result.fields.get("Next Steps", "(not parsed)"))

                if result.flags.has_warnings:
                    st.warning(
                        "**Agent check required — automated flags found:**\n\n"
                        + "\n".join(f"- {m}" for m in result.flags.messages())
                    )
                else:
                    st.success("Grounding check passed: no ungrounded IDs, amounts, dates, or loops flagged.")
                st.caption(
                    f"Mode: `{result.mode}` | Latency: `{result.latency_ms:.1f} ms` | "
                    f"Model folder: `{result.model_size_bytes:,} bytes ({result.model_size_mb:.3f} MB)`"
                )
