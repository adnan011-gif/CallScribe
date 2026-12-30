"""CallScribe offline Streamlit web app (CPU-only CTranslate2 int8, zero network calls)."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from callscribe.inference import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    MAX_MODEL_BYTES,
    CallScribeSummarizer,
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
st.caption("Offline call center summarizer for **Hindi, English, and Hinglish** transcripts (CPU-only, zero network calls).")

summarizer = load_summarizer()
size_mb = summarizer.model_size_bytes / 1_000_000
limit_mb = MAX_MODEL_BYTES / 1_000_000

meta_c1, meta_c2, meta_c3 = st.columns(3)
meta_c1.metric("Model Size", f"{size_mb:.2f} MB", f"Limit < {limit_mb:.0f} MB")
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

if st.button("Summarize Call", type="primary", use_container_width=True):
    if not transcript.strip():
        st.warning("Please paste or upload a transcript first.")
    else:
        with st.spinner("Generating 5-field English summary on CPU..."):
            result = summarizer.summarize(transcript, mode=mode_key)

        st.subheader("Call Notes")
        res_c1, res_c2, res_c3 = st.columns(3)
        res_c1.markdown(f"**Call Status:** {_status_badge(result.fields.get('Call Status', ''))}")
        res_c2.markdown(f"**Customer Sentiment:** {_sentiment_badge(result.fields.get('Customer Sentiment', ''))}")
        res_c3.metric("Latency", f"{result.latency_ms:.0f} ms")

        st.markdown("**Call Summary**")
        st.write(result.fields.get("Call Summary", "(not parsed)"))

        st.markdown("**Action Taken**")
        st.write(result.fields.get("Action Taken", "(not parsed)"))

        st.markdown("**Next Steps**")
        st.write(result.fields.get("Next Steps", "(not parsed)"))

        st.divider()
        if result.flags.has_warnings:
            st.warning(
                "**Agent check required — automated flags found:**\n\n"
                + "\n".join(f"- {m}" for m in result.flags.messages())
            )
        else:
            st.success("Grounding check passed: no ungrounded IDs, amounts, dates, or repetition loops flagged.")

        with st.expander("Raw model output & details"):
            st.text(result.truncated_text)
            st.caption(
                f"Mode: `{result.mode}` | Latency: `{result.latency_ms:.1f} ms` | "
                f"Model folder: `{result.model_size_bytes:,} bytes ({result.model_size_mb:.3f} MB)`"
            )
