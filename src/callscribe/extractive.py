"""Deterministic, zero-hallucination offline extractive summarizer for CallScribe.

Supports English, Hindi (Devanagari), and Hinglish transcripts using pure Python
stdlib regex/keyword rules. NEVER paraphrases or translates quoted lines — every
output quote is copied verbatim from its original speaker turn.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

_TURN_RE = re.compile(r"^\s*(Agent|Customer)\s*:\s*(.*)$", re.IGNORECASE)

# IDs: multi-hyphen (TE-SR-2044, LL-INC-318), single-hyphen (QC-731905, ACC-12345678),
# unhyphenated alphanumeric (SK789456, FN45219, TXN784521, CMP90812), and masked ****1234.
_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b[A-Z]{1,5}(?:-[A-Z]{1,5})+-\d{3,12}\b"),
    re.compile(r"\b[A-Z]{2,5}-\d{3,12}\b"),
    re.compile(r"\b[A-Z]{2,5}\d{4,10}\b"),
    re.compile(r"\*{4}\d{4}\b"),
)
_PHONE_RE = re.compile(r"(?<!\d)[6-9]\d{9}(?!\d)")

_AMOUNT_RE = re.compile(
    r"(?:₹\s*[0-9][0-9,]*(?:\.\d{1,2})?"
    r"|(?:Rs\.?|INR)\s*[0-9][0-9,]*(?:\.\d{1,2})?"
    r"|[0-9][0-9,]*(?:\.\d{1,2})?\s*(?:rupees?|INR|Rs\.?|रुपये|रुपए|रु\.?))",
    re.IGNORECASE,
)

_EN_MONTHS = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_HI_MONTHS = r"(?:जनवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|सितम्बर|अक्टूबर|नवंबर|नवम्बर|दिसंबर|दिसम्बर)"
_DATE_RE = re.compile(
    rf"(?<![\w\u0900-\u097f])(?:"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_EN_MONTHS}|{_HI_MONTHS})"
    rf"|{_EN_MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?"
    rf"|\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?"
    rf"|yesterday\s+(?:morning|afternoon|evening|night)|yesterday"
    rf"|tomorrow\s+(?:morning|afternoon|evening|night)|tomorrow"
    rf"|today"
    rf"|kal\s+se|parso|kal|aaj"
    rf"|आज|कल\s+से|कल|परसों"
    rf")(?![\w\u0900-\u097f])",
    re.IGNORECASE,
)

_TIMELINE_RE = re.compile(
    r"(?:"
    r"within\s+\d+(?:\s*(?:to|-)\s*\d+)?\s+(?:working\s+|business\s+)?(?:minutes?|mins?|hours?|hrs?|days?|weeks?)"
    r"|in\s+\d+(?:\s*(?:to|-)\s*\d+)?\s+(?:working\s+|business\s+)?(?:minutes?|mins?|hours?|hrs?|days?|weeks?)"
    r"|अगले\s+(?:\d+|एक|दो|तीन|चार|पाँच|पांच|सात)\s+दिन(?:ों)?(?:\s+के\s+अंदर|\s+में)?"
    r"|(?:\d+|एक|दो|तीन|चार|पाँच|पांच|सात)\s+(?:कार्य\s+)?(?:दिन(?:ों)?|घंटे|घंटों)\s*(?:के\s+अंदर|में)"
    r")",
    re.IGNORECASE,
)

# --- Multilingual Cue Patterns (EN + Hinglish + Hindi Devanagari) ---

_TRIVIAL_TURN_RE = re.compile(
    r"^[\s\.,!।?]*(?:hi|hello|hey|yes|yeah|no|okay|ok|sure|fine|alright|thanks?|thank\s+you|"
    r"good\s+(?:morning|afternoon|evening)|welcome|ji|haan(?:\s+ji)?|nahi|theek\s+hai|accha|"
    r"shukriya|dhanyawad|जी(?:\s+नमस्ते)?|हाँ(?:\s+जी)?|हां|ठीक\s+है|धन्यवाद|नमस्ते|नमस्कार|"
    r"शुक्रिया|please\s+hold|just\s+give\s+me\s+a\s+moment|have\s+a\s+(?:nice|good)\s+day|"
    r"आपका\s+दिन\s+शुभ\s+हो)[\s\.,!।?]*$",
    re.IGNORECASE,
)

_CUSTOMER_PROBLEM_RE = re.compile(
    r"(?:\b(?:issue|problem|slow|not\s+(?:working|able|received|delivered|arrived|getting|showing)|"
    r"hasn'?t\s+received|didn'?t\s+receive|never\s+received|won'?t\s+work|can'?t|cannot|unable|"
    r"wrong|missing|damaged|broken|defective|delay(?:ed)?|late|pending|failed|error|stuck|"
    r"deducted|debited|charged|overcharged|refund|replace(?:ment)?|return|cancel|complaint|"
    r"dispute|money\s+back|no\s+improvement|already\s+restarted|without\s+visiting|"
    r"extra\s+charge|disconnected|dropped|outage|blocked|locked|expired|fraud|unauthorized|"
    r"bahut\s+slow|nahi\s+(?:hua|ho\s+raha|aa\s+raha|mila|chala|chal\s+raha)|dikkat|galat|kharab|"
    r"band\s+kar\s+di|extra\s+charge|paise\s+(?:kat|wapas))\b"
    r"|ऑर्डर|डिलीवरी|गलत|ब्लू|नहीं\s+मिला|नहीं\s+मिली|निकली|खराब|टूटा|नुकसान|दिक्कत|समस्या|"
    r"परेशानी|रिप्लेसमेंट|पैसे\s+वापस|कट\s+गए|एक्स्ट्रा\s+चार्ज|अतिरिक्त\s+शुल्क|लेट|देरी|"
    r"बंद|शिकायत|फेल|पेंडिंग|काम\s+नहीं|चालू\s+नहीं|नहीं\s+आया)",
    re.IGNORECASE,
)

_CUSTOMER_ID_ONLY_RE = re.compile(
    r"^(?:(?:yes|ji|haan|okay|ok|sure)[\s,\.।]*)?(?:it'?s|my|mera|मेरा|यह)?\s*"
    r"(?:order|transaction|ticket|account|policy|mobile|phone|number|id|ऑर्डर|आईडी|नंबर)?"
    r"[\s\w\u0900-\u097f]{0,25}?\b(?:[A-Z]{2,5}\d{4,10}|\d{10}|\*{4}\d{4})\b[\s\w\u0900-\u097f]{0,12}[\.।]?$",
    re.IGNORECASE,
)

_AGENT_PURE_FILLER_RE = re.compile(
    r"(?:^thank\s+you\.\s*just\s+give\s+me\s+a\s+moment"
    r"|^धन्यवाद[।!\.\s]*एक\s+मिनट"
    r"|how\s+(?:may|can)\s+i\s+help\s+you"
    r"|मैं\s+आपकी\s+क्या\s+सहायता\s+कर\s+सकती\s+हूँ"
    r"|मैं\s+आपकी\s+क्या\s+मदद\s+कर\s+सकता\s+हूँ"
    r"|can\s+you\s+(?:please\s+)?share\s+your"
    r"|could\s+you\s+(?:please\s+)?confirm\s+whether\s+you\s+received"
    r"|क्या\s+आप\s+मुझे\s+अपना.*बता\s+सकते\s+हैं"
    r"|have\s+a\s+(?:nice|good)\s+day"
    r"|आपका\s+दिन\s+शुभ\s+हो"
    r"|let\s+me\s+check\s+your\s+connection\s+status)",
    re.IGNORECASE,
)

_AGENT_ACTION_RE = re.compile(
    r"(?:\b(?:i'?ve\s+(?:checked|registered|added|raised|created|updated|initiated|cancelled|blocked|reset|sent|forwarded|escalated|transferred)|"
    r"i\s+have\s+(?:checked|registered|added|raised|created|updated|initiated|cancelled|blocked|reset|sent|forwarded|escalated|transferred)|"
    r"i'?ll\s+(?:raise|send|create|check|forward|escalate|update|call|follow\s+up|process|arrange|initiate)|"
    r"i\s+will\s+(?:raise|send|create|check|forward|escalate|update|call|follow\s+up|process|arrange|initiate)|"
    r"will\s+(?:be\s+)?(?:reversed|refunded|delivered|sent|processed|picked\s+up|visit|resolved|credited|updated)|"
    r"may\s+need\s+to\s+send|we\s+need\s+to\s+send|"
    r"i\s+can\s+see\s+that|showing\s+as\s+pending|"
    r"service\s+request\s+number|complaint\s+reference\s+number|ticket\s+(?:number|id)|reference\s+number|"
    r"high\s+priority|technician|receiving\s+bank|signal\s+fluctuation|"
    r"no\s+extra\s+charge|free\s+of\s+cost|within\s+\d+)\b"
    r"|दर्ज\s+कर\s+दी|डाल\s+सकती\s+हूँ|डाल\s+सकता\s+हूँ|भेज\s+दिया\s+जाएगा|हो\s+जाएगा|"
    r"पिकअप|रिप्लेसमेंट\s+रिक्वेस्ट|अतिरिक्त\s+शुल्क\s+नहीं|कोई\s+चार्ज\s+नहीं|अगले\s+\S+\s+दिन|"
    r"टिकट|बना\s+दिया|चेक\s+कर\s+दिया|एस्केलेट|ट्रांसफर|रिफंड|दिख\s+रहा\s+है)",
    re.IGNORECASE,
)

# --- Status & Sentiment Rules (always marked "please confirm") ---

_ESCALATED_RE = re.compile(
    r"(?:\b(?:escalat\w*|hand(?:ed|ing)?\s+over|transfer(?:red|ring)?\s+(?:to|this|the)|"
    r"forward(?:ed|ing)?\s+to|send\s+a\s+technician|technician\s+will\s+visit|"
    r"field\s+(?:engineer|team|technician)|senior\s+(?:team|desk|manager)|"
    r"supervisor|specialist\s+team|review\s+team|audit\s+team|backend\s+team|logistics\s+team)\b"
    r"|एस्केलेट|ट्रांसफर|वरिष्ठ|दूसरी\s+टीम|टेक्नीशियन)",
    re.IGNORECASE,
)
_RESOLVED_RE = re.compile(
    r"(?:\b(?:issue\s+is\s+(?:now\s+)?resolved|fixed\s+now|working\s+now|restored\s+now|"
    r"has\s+been\s+resolved|confirmed\s+it\s+is\s+working|completed\s+during\s+the\s+call)\b"
    r"|ठीक\s+हो\s+गया|चालू\s+हो\s+गया|समस्या\s+हल\s+हो\s+गई)",
    re.IGNORECASE,
)
_PENDING_FUTURE_RE = re.compile(
    r"(?:\b(?:pending|within\s+\d+|will\s+(?:be\s+)?(?:reversed|visit|picked\s+up|sent|refunded|processed|call\s+back)|"
    r"registered\s+a\s+complaint|raise\s+a\s+service\s+request|please\s+upload|once\s+received)\b"
    r"|दर्ज\s+कर\s+दी|भेज\s+दिया\s+जाएगा|हो\s+जाएगा|अगले\s+\S+\s+दिन|पिकअप|पेंडिंग)",
    re.IGNORECASE,
)

_NEGATIVE_END_RE = re.compile(
    r"(?:\b(?:worst|terrible|angry|unacceptable|frustrated|useless|cheated|pathetic|"
    r"disappointed|not\s+happy|not\s+satisfied|bad\s+service|waste\s+of\s+time|"
    r"cancel\s+my|close\s+my\s+account|escalate\s+this|complaint\s+against)\b"
    r"|bekaar|bakwas|ghatiya|naraz|pareshan|gussa|bahut\s+bura"
    r"|बहुत\s+खराब|बेकार|परेशान|नाराज़|नाराज|गुस्सा|संतुष्ट\s+नहीं|धोखा)",
    re.IGNORECASE,
)
_POSITIVE_END_RE = re.compile(
    r"(?:\b(?:awesome|wonderful|excellent|great\s+(?:service|help|job)|very\s+helpful|"
    r"really\s+appreciate|so\s+happy|thank\s+you\s+so\s+much|thanks\s+a\s+lot|perfect)\b"
    r"|bahut\s+(?:accha|badhiya|shukriya|dhanyawad)|shukriya\s+madam|great\s+help"
    r"|बहुत\s+अच्छा|बढ़िया|बहुत\s+धन्यवाद|खुश\s+हूँ|काफी\s+मदद\s+मिली)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Turn:
    speaker: str  # "Agent" or "Customer"
    text: str     # Exact verbatim text of that turn


@dataclass
class ExtractedDetails:
    ids: list[str] = field(default_factory=list)
    phone_numbers: list[str] = field(default_factory=list)
    amounts: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    timelines: list[str] = field(default_factory=list)


@dataclass
class ExtractiveSummary:
    customer_issue_quotes: list[str]
    action_next_step_quotes: list[str]
    details: ExtractedDetails
    suggested_status: str
    status_reason: str
    suggested_sentiment: str
    sentiment_reason: str
    turns_parsed: int


def parse_turns(transcript: str) -> list[Turn]:
    """Parse Agent/Customer turns while preserving exact verbatim wording."""
    turns: list[Turn] = []
    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _TURN_RE.match(line)
        if m:
            speaker = "Agent" if m.group(1).lower() == "agent" else "Customer"
            text = m.group(2).strip()
            if text:
                turns.append(Turn(speaker=speaker, text=text))
        elif turns:
            # Continuation of previous speaker turn without repeated label.
            turns[-1] = Turn(speaker=turns[-1].speaker, text=f"{turns[-1].text} {line}")
    return turns


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        norm = item.strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            out.append(item.strip())
    return out


def extract_details(transcript: str) -> ExtractedDetails:
    """Copy IDs, phone numbers, amounts, dates, and timelines verbatim."""
    phones = _dedupe_preserve_order(_PHONE_RE.findall(transcript))
    phone_set = set(phones)

    raw_ids: list[str] = []
    for pat in _ID_PATTERNS:
        for m in pat.finditer(transcript):
            val = m.group(0)
            if val not in phone_set:
                raw_ids.append(val)
    ids = _dedupe_preserve_order(raw_ids)

    amounts = _dedupe_preserve_order([m.group(0).strip() for m in _AMOUNT_RE.finditer(transcript)])
    dates = _dedupe_preserve_order([m.group(0).strip() for m in _DATE_RE.finditer(transcript)])
    timelines = _dedupe_preserve_order([m.group(0).strip() for m in _TIMELINE_RE.finditer(transcript)])

    return ExtractedDetails(
        ids=ids,
        phone_numbers=phones,
        amounts=amounts,
        dates=dates,
        timelines=timelines,
    )


def extract_customer_issue_quotes(turns: list[Turn], max_quotes: int = 3) -> list[str]:
    """Quote the customer's main problem turns verbatim (in chronological order)."""
    candidates: list[tuple[int, int, str]] = []  # (score, turn_idx, exact_text)
    for idx, t in enumerate(turns):
        if t.speaker != "Customer":
            continue
        if _TRIVIAL_TURN_RE.match(t.text):
            continue
        if _CUSTOMER_ID_ONLY_RE.match(t.text) and len(t.text.split()) <= 10:
            continue
        hits = len(_CUSTOMER_PROBLEM_RE.findall(t.text))
        if hits == 0:
            continue
        score = hits * 3
        if len(t.text.split()) >= 10:
            score += 2
        if not candidates:
            score += 2  # boost customer's opening statement of the problem
        candidates.append((score, idx, t.text))

    if not candidates:
        # Fallback: first substantive non-ID customer turn verbatim.
        for t in turns:
            if t.speaker == "Customer" and not _TRIVIAL_TURN_RE.match(t.text) and not _CUSTOMER_ID_ONLY_RE.match(t.text):
                return [t.text]
        return []

    top = sorted(candidates, key=lambda x: (-x[0], x[1]))[:max_quotes]
    top_chrono = sorted(top, key=lambda x: x[1])
    return [text for _score, _idx, text in top_chrono]


def extract_agent_action_quotes(turns: list[Turn]) -> list[str]:
    """Quote agent turns containing actions, findings, promises, or timelines verbatim."""
    quotes: list[str] = []
    for t in turns:
        if t.speaker != "Agent":
            continue
        if _TRIVIAL_TURN_RE.match(t.text):
            continue
        if _AGENT_PURE_FILLER_RE.search(t.text):
            continue
        if _AGENT_ACTION_RE.search(t.text) or _TIMELINE_RE.search(t.text):
            quotes.append(t.text)
    return quotes


def suggest_status_and_sentiment(
    turns: list[Turn],
    details: ExtractedDetails,
) -> tuple[str, str, str, str]:
    """Suggest (status, status_reason, sentiment, sentiment_reason) from simple rules."""
    agent_text = " ".join(t.text for t in turns if t.speaker == "Agent")

    esc_m = _ESCALATED_RE.search(agent_text)
    res_m = _RESOLVED_RE.search(agent_text)
    pen_m = _PENDING_FUTURE_RE.search(agent_text)

    if esc_m:
        status = "Escalated"
        status_reason = f"matched handover/dispatch cue: {esc_m.group(0)!r}"
    elif res_m and not pen_m and not details.timelines:
        status = "Resolved"
        status_reason = f"matched resolved cue without pending timeline: {res_m.group(0)!r}"
    elif pen_m or details.timelines:
        cue = pen_m.group(0) if pen_m else details.timelines[0]
        status = "Pending"
        status_reason = f"matched open/follow-up cue: {cue!r}"
    else:
        status = "Pending"
        status_reason = "no clear resolution or handover cue found"

    # Sentiment reflects the END of the call (last 2 customer turns).
    cust_turns = [t.text for t in turns if t.speaker == "Customer"]
    last_cust = cust_turns[-1] if cust_turns else ""
    neg_m = _NEGATIVE_END_RE.search(last_cust)
    pos_m = _POSITIVE_END_RE.search(last_cust)

    if neg_m:
        sentiment = "Negative"
        sentiment_reason = f"closing customer turn matched negative cue: {neg_m.group(0)!r}"
    elif pos_m:
        sentiment = "Positive"
        sentiment_reason = f"closing customer turn matched positive cue: {pos_m.group(0)!r}"
    else:
        sentiment = "Neutral"
        sentiment_reason = "calm or polite closing turn (no strong positive/negative cue)"

    return status, status_reason, sentiment, sentiment_reason


def summarize_extractive(transcript: str) -> ExtractiveSummary:
    """Build a 100% verbatim extractive summary directly from transcript turns."""
    turns = parse_turns(transcript)
    details = extract_details(transcript)
    issue_quotes = extract_customer_issue_quotes(turns)
    action_quotes = extract_agent_action_quotes(turns)
    status, status_reason, sentiment, sentiment_reason = suggest_status_and_sentiment(turns, details)

    return ExtractiveSummary(
        customer_issue_quotes=issue_quotes,
        action_next_step_quotes=action_quotes,
        details=details,
        suggested_status=status,
        status_reason=status_reason,
        suggested_sentiment=sentiment,
        sentiment_reason=sentiment_reason,
        turns_parsed=len(turns),
    )
