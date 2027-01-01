"""Regression tests for the offline extractive summarizer using 3 hand-typed calls."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from callscribe.extractive import parse_turns, summarize_extractive  # noqa: E402

SHOPKART_HINDI = """Agent: नमस्कार! ShopKart कस्टमर सपोर्ट में आपका स्वागत है। मैं नेहा बात कर रही हूँ। बताइए, मैं आपकी क्या सहायता कर सकती हूँ?

Customer: जी नमस्ते। मैंने आपके ऐप से एक ब्लैक कलर की शर्ट ऑर्डर की थी, लेकिन आज जब डिलीवरी हुई तो उसमें ब्लू कलर की शर्ट निकली है।

Agent: असुविधा के लिए हमें खेद है। क्या आप मुझे अपना ऑर्डर आईडी बता सकते हैं?

Customer: जी, मेरा ऑर्डर आईडी SK789456 है।

Agent: धन्यवाद। एक मिनट, मैं आपके ऑर्डर की जानकारी चेक कर रही हूँ।

Customer: जी।

Agent: जी सर, मुझे दिख रहा है कि आपने ब्लैक कलर की शर्ट ही ऑर्डर की थी। मैं आपके लिए रिप्लेसमेंट रिक्वेस्ट डाल सकती हूँ।

Customer: हाँ, मुझे रिप्लेसमेंट ही चाहिए। मुझे पैसे वापस नहीं चाहिए, बस ब्लैक वाली शर्ट मिल जाए।

Agent: बिल्कुल सर। मैंने आपकी रिप्लेसमेंट रिक्वेस्ट दर्ज कर दी है। गलत प्रोडक्ट पिकअप होने के बाद नया प्रोडक्ट भेज दिया जाएगा। पिकअप अगले दो दिनों के अंदर हो जाएगा।

Customer: ठीक है, लेकिन मुझे कोई एक्स्ट्रा चार्ज तो नहीं देना पड़ेगा?

Agent: नहीं सर, इसके लिए कोई अतिरिक्त शुल्क नहीं लगेगा।

Customer: ठीक है, धन्यवाद।

Agent: धन्यवाद सर, आपका दिन शुभ हो।"""

FASTNET_HINGLISH = """Agent: Hello sir, welcome to FastNet customer support. This is Priya speaking. How can I help you?

Customer: Haan ji, actually mera internet kal se bahut slow chal raha hai. I am not even able to attend my office meetings properly.

Agent: I'm sorry for the inconvenience, sir. Aapka connection router se hai ya fiber broadband?

Customer: Fiber broadband hai. I've already restarted the router two-three times, but koi improvement nahi hua.

Agent: Okay sir, let me check your connection status. Can you please share your registered mobile number?

Customer: Yes, it's 9876543210.

Agent: Thank you. I can see that there is a signal fluctuation in your area. We may need to send a technician.

Customer: Okay, but please send someone today if possible. I have an important meeting tomorrow morning.

Agent: I'll raise a service request with high priority. A technician will visit your address within 24 hours.

Customer: Fine, but please make sure someone actually comes. Last time bhi complaint close kar di thi without visiting.

Agent: I understand, sir. I've added your concern to the complaint notes. Your service request number is FN45219.

Customer: Okay, thank you.

Agent: Thank you for contacting FastNet. Have a nice day."""

ABCBANK_ENGLISH = """Agent: Good afternoon, thank you for calling ABC Bank. My name is Rahul. How may I help you today?

Customer: Hi Rahul, actually I'm facing an issue with a transaction. I made a payment of 4,500 rupees yesterday evening, and the money got deducted from my account, but the other person hasn't received it.

Agent: I'm sorry about that. Don't worry, I'll check it for you. Could you please confirm whether you received any transaction reference number?

Customer: Yes, I have the message here. The transaction ID is TXN784521.

Agent: Thank you. Just give me a moment while I check the status.

Customer: Sure.

Agent: Okay, I've checked it. The transaction is currently showing as pending due to a technical issue at the receiving bank.

Customer: So, will I get my money back? Because I need to make that payment today.

Agent: Yes, if the transaction doesn't go through, the amount will automatically be reversed to your account within 3 to 5 working days.

Customer: Okay, and do I need to raise a complaint or something?

Agent: I've already registered a complaint for you. Your complaint reference number is CMP90812.

Customer: Alright, thank you for helping me.

Agent: You're welcome. Thank you for calling ABC Bank. Have a good day."""


def _assert_all_quotes_verbatim(transcript: str, summary) -> None:
    turns = parse_turns(transcript)
    cust_turns = {t.text for t in turns if t.speaker == "Customer"}
    agent_turns = {t.text for t in turns if t.speaker == "Agent"}
    assert summary.customer_issue_quotes, "expected at least one Customer issue quote"
    assert summary.action_next_step_quotes, "expected at least one Agent action quote"
    for q in summary.customer_issue_quotes:
        assert q in cust_turns, f"Customer quote was modified/paraphrased: {q!r}"
    for q in summary.action_next_step_quotes:
        assert q in agent_turns, f"Agent quote was modified/paraphrased: {q!r}"


def test_shopkart_hindi_handtyped_call() -> None:
    s = summarize_extractive(SHOPKART_HINDI)
    _assert_all_quotes_verbatim(SHOPKART_HINDI, s)

    assert any("ब्लैक कलर की शर्ट" in q and "ब्लू कलर की शर्ट" in q for q in s.customer_issue_quotes)
    assert any("रिप्लेसमेंट रिक्वेस्ट दर्ज कर दी है" in q for q in s.action_next_step_quotes)
    assert any("कोई अतिरिक्त शुल्क नहीं लगेगा" in q for q in s.action_next_step_quotes)

    assert s.details.ids == ["SK789456"]
    assert "आज" in s.details.dates
    assert "कल" not in s.details.dates  # must not false-match inside 'कलर'
    assert any("अगले दो दिनों के अंदर" in t for t in s.details.timelines)

    assert s.suggested_status == "Pending"
    assert s.suggested_sentiment == "Neutral"


def test_fastnet_hinglish_handtyped_call() -> None:
    s = summarize_extractive(FASTNET_HINGLISH)
    _assert_all_quotes_verbatim(FASTNET_HINGLISH, s)

    assert any("slow chal raha hai" in q for q in s.customer_issue_quotes)
    assert any("restarted the router" in q for q in s.customer_issue_quotes)
    assert not any("9876543210" in q for q in s.customer_issue_quotes)

    assert any("signal fluctuation" in q for q in s.action_next_step_quotes)
    assert any("within 24 hours" in q for q in s.action_next_step_quotes)
    assert any("FN45219" in q for q in s.action_next_step_quotes)

    assert s.details.ids == ["FN45219"]
    assert s.details.phone_numbers == ["9876543210"]
    assert "within 24 hours" in s.details.timelines
    assert any("kal se" in d.lower() for d in s.details.dates)
    assert any("tomorrow morning" in d.lower() for d in s.details.dates)

    assert s.suggested_status == "Escalated"
    assert s.suggested_sentiment == "Neutral"


def test_abcbank_english_handtyped_call() -> None:
    s = summarize_extractive(ABCBANK_ENGLISH)
    _assert_all_quotes_verbatim(ABCBANK_ENGLISH, s)

    assert any("4,500 rupees" in q and "hasn't received" in q for q in s.customer_issue_quotes)
    assert any("pending due to a technical issue" in q for q in s.action_next_step_quotes)
    assert any("within 3 to 5 working days" in q for q in s.action_next_step_quotes)
    assert any("CMP90812" in q for q in s.action_next_step_quotes)
    assert not any("could you please confirm whether you received" in q.lower() for q in s.action_next_step_quotes)

    assert "TXN784521" in s.details.ids
    assert "CMP90812" in s.details.ids
    assert any("4,500 rupees" in a.lower() for a in s.details.amounts)
    assert any("yesterday evening" in d.lower() for d in s.details.dates)
    assert any("today" in d.lower() for d in s.details.dates)
    assert "within 3 to 5 working days" in s.details.timelines

    assert s.suggested_status == "Pending"
    assert s.suggested_sentiment == "Neutral"


def test_app_shows_ai_summary_and_check_against_the_call() -> None:
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    ast.parse(src, filename="app.py")
    ai_idx = src.index("AI summary (fine-tuned mT5-small) - verify before saving")
    check_idx = src.index("Check against the call")
    assert ai_idx < check_idx
    assert "summarize_extractive(transcript)" in src
    assert 'summarizer.summarize(transcript, mode="beam4_no_penalty")' in src
    assert "st.radio" not in src
    assert "Decoding Mode" not in src
    assert "greedy" not in src.lower()
    assert "please confirm" in src.lower()
