#!/usr/bin/env python3
"""Generate CallScribe synthetic call transcripts and 7-field notes via Gemini free tier.

Uses the Gemini REST API with model ``gemini-3.1-flash-lite`` (no paid services,
no extra SDK dependency). Generates unique per-call entity seeds (names,
domain-matched fake IDs ACC/ORD/POL/TKT, amounts, dates), enforces strict
grounding, end-of-call sentiment, handover escalation, OTP safety, and
Hinglish code-switching validation, applies safe ASR-style noise ONLY to
transcripts without altering protected tokens or negations, saves progress
after every completed request for resume, and stops cleanly on daily quota.

Usage:
    python scripts/generate_data.py --mode review --batch-size 10 --output data/samples/review_20_v3.jsonl

Validate an existing JSONL file without any network calls:
    python scripts/generate_data.py --check-only data/samples/review_20_v3.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from callscribe.schema import (  # noqa: E402
    CALL_STATUS_VALUES,
    SENTIMENT_RULE,
    SENTIMENT_VALUES,
    STATUS_RULES,
    CallSummary,
)

DEFAULT_MODEL = "gemini-3.1-flash-lite"
DEFAULT_BATCH_SIZE = 5
FREE_TIER_RPM = 15
FREE_TIER_TPM = 250_000
FREE_TIER_RPD = 500
DEFAULT_MIN_INTERVAL_SECONDS = 4.5  # ~13.3 RPM ceiling (under confirmed 15 RPM free-tier limit)
DEFAULT_MAX_RETRIES = 3
DEFAULT_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_WORKERS = 3
MAX_ALLOWED_WORKERS = 3
API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_ENV_FILE = ROOT / ".env"

DOMAINS: tuple[str, ...] = ("telecom", "banking", "e-commerce", "broadband", "insurance")
LANGUAGES: tuple[str, ...] = ("english", "hindi", "hinglish")
LENGTH_BUCKETS: tuple[str, ...] = ("short", "medium", "long")

DOMAIN_ID_PREFIX: dict[str, tuple[str, str]] = {
    "telecom": ("ACC", "account"),
    "banking": ("ACC", "account"),
    "broadband": ("ACC", "account"),
    "e-commerce": ("ORD", "order"),
    "insurance": ("POL", "policy"),
}

AGENT_NAME_POOL: tuple[str, ...] = (
    "Ananya", "Karan", "Deepak", "Meera", "Suresh", "Kavita", "Nitin", "Pooja",
    "Arjun", "Divya", "Manish", "Shruti", "Varun", "Neha", "Gaurav", "Ritika",
    "Harsh", "Swati", "Tarun", "Komal", "Nikhil", "Bhavna", "Pranav", "Sonal",
)

CUSTOMER_NAME_POOL: tuple[str, ...] = (
    "Sandeep Verma", "Ritu Joshi", "Mahesh Nair", "Sunita Rao", "Pankaj Gupta",
    "Seema Kulkarni", "Dinesh Tiwari", "Rekha Menon", "Ashok Patel", "Geeta Iyer",
    "Rajendra Singh", "Pallavi Deshmukh", "Vivek Bansal", "Anita Malhotra", "Mohit Jain",
    "Kiran Kapoor", "Sagar Reddy", "Meenakshi Shah", "Prakash Yadav", "Lata Mishra",
    "Hemant Chatterjee", "Usha Pillai", "Alok Dubey", "Nisha Agarwal",
)

FAKE_DATES: tuple[str, ...] = (
    "3 January", "17 February", "6 March", "22 April", "11 May", "28 June",
    "9 July", "14 August", "5 September", "19 October", "27 November", "8 December",
    "2 April", "16 May", "25 July", "13 September", "4 October", "21 November",
    "10 January", "15 March",
)

FAKE_AMOUNTS: tuple[int, ...] = (
    299, 349, 479, 599, 749, 899, 1150, 1499, 1850, 2340,
    2799, 3450, 4280, 5600, 6850, 8900, 11250, 14700, 18500, 24300,
)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_QUOTA_STOP = 2

LENGTH_GUIDANCE: dict[str, str] = {
    "short": "6-10 alternating Agent/Customer turns (concise call)",
    "medium": "12-18 alternating Agent/Customer turns (moderate call)",
    "long": "20-28 alternating Agent/Customer turns (detailed call with back-and-forth)",
}

LANGUAGE_GUIDANCE: dict[str, str] = {
    "english": "Natural Indian-English call center conversation in Latin script.",
    "hindi": (
        "Everyday spoken Hindi written in Devanagari script with natural common English loanwords "
        "(e.g., ऑर्डर, रिचार्ज, अकाउंट, कार्ड, टिकट, नेटवर्क, बैलेंस, ईमेल — avoid stiff textbook Hindi). "
        "Keep speaker labels as 'Agent:' and 'Customer:'."
    ),
    "hinglish": (
        "True code-switched Hinglish in Latin script: MOST turns from BOTH Agent and Customer MUST contain "
        "natural Hindi words (e.g., hai, hain, mera, aap, aapka, nahi, haan, accha, matlab, abhi, kal, "
        "kar, raha, rahi, ho gaya, batao, bataiye, de dijiye, milega, chahiye, lekin, toh, kya, kaise, kab) "
        "mixed with English technical/support words. Do NOT write English-only turns."
    ),
}

# Hand-balanced 20-sample review plan: 2 batches x 10 calls (or 4 x 5).
# Covers all 5 domains (4 each), 3 languages (6 EN, 6 HI, 8 Hinglish = 30/30/40%),
# all 3 statuses (7 Resolved, 7 Pending, 6 Escalated), all 3 sentiments,
# and all 3 length buckets.
# Any handover to another team (including logistics) is Escalated.
# Pending scenarios stay strictly open with NO handover to any other team/partner/senior.
REVIEW_SCENARIO_SEEDS: tuple[tuple[str, str, str, str, str, str], ...] = (
    # Group 1
    ("telecom", "english", "Resolved", "Positive", "short", "Prepaid recharge delayed; same agent refreshed line and customer confirmed data worked live"),
    ("banking", "hindi", "Escalated", "Negative", "medium", "Unauthorized card transaction reported; card blocked and handed to fraud team"),
    ("e-commerce", "hinglish", "Pending", "Neutral", "medium", "Delayed parcel delivery; customer asked to confirm alternate delivery landmark by tomorrow while same agent keeps call-back open, NO handover to any other team or logistics"),
    ("broadband", "english", "Resolved", "Neutral", "long", "Intermittent Wi-Fi drops fixed on call after customer restarted their ONT device and agent updated Wi-Fi channel"),
    ("insurance", "hinglish", "Escalated", "Negative", "long", "Cashless hospital claim pre-auth rejected; raised to senior claims desk"),
    ("telecom", "hindi", "Pending", "Negative", "short", "SIM swap KYC incomplete; waiting for customer to submit original Aadhaar card at nearest store, NO team handover"),
    ("banking", "hinglish", "Resolved", "Positive", "medium", "Netbanking transfer limit updated and confirmed active during the call (no OTP/PIN asked by agent)"),
    ("e-commerce", "english", "Escalated", "Negative", "medium", "Wrong electronic item delivered; return policy exception handed to supervisor"),
    ("broadband", "hindi", "Pending", "Neutral", "short", "Fiber relocation requested; waiting on customer to confirm preferred date and new address, NO handover yet"),
    ("insurance", "english", "Resolved", "Positive", "medium", "Policy renewal receipt resent to registered email and customer confirmed receipt on call"),
    # Group 2
    ("telecom", "hinglish", "Escalated", "Negative", "long", "Postpaid roaming overcharge dispute raised to billing audit team"),
    ("banking", "english", "Pending", "Neutral", "short", "Home loan NOC requested; waiting for customer to upload final closure letter, same agent owns ticket with NO handover"),
    ("e-commerce", "hindi", "Resolved", "Positive", "medium", "Coupon discount missing at checkout; wallet credit issued AND customer confirmed seeing the updated wallet balance on call"),
    ("broadband", "hinglish", "Escalated", "Negative", "medium", "Fiber line cut after roadwork; escalated to regional NOC repair team"),
    ("insurance", "hindi", "Pending", "Negative", "long", "Motor claim waiting for customer to upload two remaining bumper photos in app; NO team handover"),
    ("telecom", "hinglish", "Pending", "Neutral", "medium", "Number portability request waiting for customer to send PORT SMS to 1900 themselves; NO team handover"),
    ("banking", "hinglish", "Resolved", "Positive", "short", "Customer guided to reset UPI PIN inside official app themselves (agent NEVER asks for PIN/OTP/password)"),
    ("e-commerce", "hinglish", "Resolved", "Neutral", "long", "Order cancelled before dispatch and customer confirmed receiving cancellation SMS during the call"),
    ("broadband", "english", "Pending", "Negative", "long", "Plan downgrade billing check kept open by same agent awaiting tomorrow's automated invoice run, NO handover"),
    ("insurance", "hindi", "Escalated", "Neutral", "short", "Nominee name correction raised to underwriting team for verification (ticket confirmation read out on call)"),
)

TEST10_SCENARIO_SEEDS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("telecom", "english", "Resolved", "Positive", "short", "Caller ID service activated and confirmed on call"),
    ("banking", "hindi", "Pending", "Neutral", "medium", "Cheque book address confirmation pending from customer; NO team handover"),
    ("e-commerce", "hinglish", "Escalated", "Negative", "long", "Damaged laptop delivered and return window blocked; sent to grievance team"),
    ("broadband", "english", "Escalated", "Negative", "medium", "Static IP provisioning stuck after payment; handed to backend network team"),
    ("insurance", "hindi", "Resolved", "Positive", "short", "Policy soft copy sent to updated email and confirmed received"),
    ("telecom", "hinglish", "Escalated", "Negative", "medium", "Repeated call drops in home area escalated to RF network team"),
    ("banking", "english", "Resolved", "Neutral", "long", "Customer guided to enable debit card international usage themselves in official app (no OTP/PIN asked)"),
    ("e-commerce", "hindi", "Pending", "Neutral", "short", "Replacement size confirmation awaited from customer before scheduling pickup; NO team handover"),
    ("broadband", "hinglish", "Resolved", "Positive", "medium", "DNS routing issue fixed after remote router profile push and confirmed working"),
    ("insurance", "hinglish", "Escalated", "Negative", "long", "Reimbursement claim short-paid; escalated to medical audit desk"),
)

# Common Romanized Hindi words for Hinglish verification (lowercase tokens).
ROMAN_HINDI_WORDS: frozenset[str] = frozenset(
    {
        "mera", "meri", "mere", "aap", "aapka", "aapki", "aapke", "aapko", "apna", "apni", "apne",
        "hai", "hain", "tha", "thi", "the", "hoon", "hu", "honge", "hoga", "hogi", "hua", "hui", "hue",
        "kar", "karo", "karna", "karni", "karta", "karti", "karte", "karunga", "karungi", "kare",
        "raha", "rahi", "rahe", "ho", "gaya", "gayi", "gaye", "hogaya", "nahi", "nahin", "mat",
        "haan", "han", "ji", "accha", "acha", "thik", "theek", "matlab", "abhi", "kal", "aaj",
        "kab", "kaise", "kyu", "kyun", "kya", "bhi", "par", "lekin", "magar", "aur", "toh", "to",
        "baad", "pehle", "de", "do", "dijiye", "dena", "dunga", "dungi", "diya", "diye", "liya",
        "bata", "batao", "bataye", "batayein", "batana", "bataiye", "milega", "milegi", "mila", "mil",
        "chahiye", "chahta", "chahti", "ye", "yeh", "woh", "wo", "mujhe", "mujhko", "hum", "hume",
        "hamara", "hamari", "hamare", "humara", "humari", "humare", "se", "ko", "ka", "ki", "ke",
        "mein", "me", "pe", "tak", "liye", "wala", "wali", "wale", "paise", "paisa", "rupaye", "rupees",
        "kitna", "kitne", "kitni", "bahut", "bohot", "zyada", "thoda", "thodi", "jaldi", "rukiye", "ruko",
        "dekho", "dekh", "dekhta", "dekhti", "dekhna", "bhej", "bhejo", "bhejna", "bheja", "sun", "suno",
        "samajh", "samjha", "pareshani", "shukriya", "dhanyavad", "kripya", "sirf", "dobara", "phir",
        "waise", "yaar", "arre", "are", "lag", "lagega", "lagegi", "padega", "padegi", "sakta", "sakti",
        "sakte", "chala", "kuch", "sab", "koi", "bhai", "bilkul", "zaroor", "zaroori", "ek", "dono",
        "waapas", "wapas", "saath", "sath", "ghar", "yaha", "yahan", "waha", "wahan", "kyuki", "kyunki",
        "isse", "usko", "isko", "unhe", "inhe", "bura", "galat", "sahi", "pata", "kaafi", "seedha",
        "turant", "intezar", "madad", "dikkat", "samasya", "nuksan", "din", "raat", "subah", "shaam",
        "mahina", "saal", "hafte", "ghante", "ghanta", "baje", "jab", "tab", "agar", "nahito",
    }
)

# Protected negations that ASR noise must NEVER modify or delete.
NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "no", "not", "never", "none", "nothing", "neither", "nor",
        "cannot", "can't", "cant", "don't", "dont", "didn't", "didnt",
        "doesn't", "doesnt", "won't", "wont", "isn't", "isnt", "aren't", "arent",
        "wasn't", "wasnt", "weren't", "werent", "haven't", "havent", "hasn't", "hasnt",
        "nahi", "nahin", "mat", "na", "नहीं", "मत", "ना",
    }
)

# Safe word-level ASR substitutions (never touch names, IDs, amounts, dates, negations, speaker labels).
_EN_ASR_SUBS: tuple[tuple[str, str], ...] = (
    ("going to", "gonna"),
    ("want to", "wanna"),
    ("kind of", "kinda"),
    ("wait a second", "wait second"),
    ("right now", "rite now"),
    ("actually", "actualy"),
    ("tomorrow", "tomorow"),
    ("received", "recieved"),
    ("receipt", "recipt"),
    ("because", "becuase"),
    ("already", "all ready"),
    ("please", "pleas"),
    ("okay", "ok"),
    ("problem", "problm"),
    ("message", "mesage"),
)

_HI_ASR_SUBS: tuple[tuple[str, str], ...] = (
    ("कृपया", "कृप्या"),
    ("धन्यवाद", "धन्यवाद्"),
    ("क्योंकि", "क्यूंकी"),
    ("अच्छा", "अछा"),
    ("बिल्कुल", "बिलकुल"),
    ("ठीक है", "ठीक हे"),
    ("सकते हैं", "सकते हे"),
    ("रहे हैं", "रहे हे"),
    ("हो जाएगा", "हो जायेगा"),
)


@dataclass(frozen=True)
class CallSpec:
    sample_id: str
    batch_id: int
    domain: str
    language: str
    call_status: str
    customer_sentiment: str
    length_bucket: str
    scenario: str
    include_noise: bool = True
    use_full_fake_id: bool = False
    agent_name: str = ""
    customer_name: str = ""
    primary_id: str = ""
    primary_id_kind: str = "account"
    ticket_id: str = ""
    amount_inr: int = 0
    event_date: str = ""


class QuotaExhaustedError(RuntimeError):
    """Raised when daily quota or billing stops free-tier generation."""


class TransientAPIError(RuntimeError):
    """Raised on retryable HTTP 429 (per-minute) or 5xx responses."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def build_specs_from_seeds(
    seeds: Sequence[tuple[str, str, str, str, str, str]],
    prefix: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    rng_seed: int = 20261228,
) -> list[CallSpec]:
    rng = random.Random(rng_seed)
    agent_names = list(AGENT_NAME_POOL)
    customer_names = list(CUSTOMER_NAME_POOL)
    dates = list(FAKE_DATES)
    amounts = list(FAKE_AMOUNTS)
    rng.shuffle(agent_names)
    rng.shuffle(customer_names)
    rng.shuffle(dates)
    rng.shuffle(amounts)

    used_ids: set[str] = set()

    def unique_full_id(id_prefix: str) -> str:
        while True:
            cand = f"{id_prefix}-{rng.randint(10000000, 99999999)}"
            if cand not in used_ids:
                used_ids.add(cand)
                return cand

    def unique_masked_id() -> str:
        while True:
            cand = f"****{rng.randint(1000, 9999)}"
            if cand not in used_ids:
                used_ids.add(cand)
                return cand

    specs: list[CallSpec] = []
    for idx, (domain, lang, status, sentiment, length, scenario) in enumerate(seeds, start=1):
        batch_id = (idx - 1) // batch_size + 1
        # Mark 70% of calls (>= 60%) for explicit noise (fillers, interruptions, self-corrections, ASR).
        include_noise = (idx % 10) not in (3, 7, 9)
        # Mix full fake IDs (50%) and masked IDs (50%).
        use_full_fake_id = (idx % 2) == 1
        id_prefix, id_kind = DOMAIN_ID_PREFIX[domain]
        primary_id = unique_full_id(id_prefix) if use_full_fake_id else unique_masked_id()
        ticket_id = unique_full_id("TKT") if status in ("Escalated", "Pending") else ""
        specs.append(
            CallSpec(
                sample_id=f"{prefix}_{idx:03d}",
                batch_id=batch_id,
                domain=domain,
                language=lang,
                call_status=status,
                customer_sentiment=sentiment,
                length_bucket=length,
                scenario=scenario,
                include_noise=include_noise,
                use_full_fake_id=use_full_fake_id,
                agent_name=agent_names[(idx - 1) % len(agent_names)],
                customer_name=customer_names[(idx - 1) % len(customer_names)],
                primary_id=primary_id,
                primary_id_kind=id_kind,
                ticket_id=ticket_id,
                amount_inr=amounts[(idx - 1) % len(amounts)],
                event_date=dates[(idx - 1) % len(dates)],
            )
        )
    return specs


def build_review_specs(batch_size: int = 10, prefix: str = "review_v3") -> list[CallSpec]:
    return build_specs_from_seeds(REVIEW_SCENARIO_SEEDS, prefix=prefix, batch_size=batch_size, rng_seed=20261229)


def build_test10_specs() -> list[CallSpec]:
    return build_specs_from_seeds(TEST10_SCENARIO_SEEDS, prefix="test10", batch_size=10, rng_seed=20261230)


def chunk_specs(specs: Sequence[CallSpec], batch_size: int) -> list[list[CallSpec]]:
    return [list(specs[i : i + batch_size]) for i in range(0, len(specs), batch_size)]


def build_response_schema() -> dict[str, Any]:
    return {
        "type": "ARRAY",
        "items": {
            "type": "OBJECT",
            "properties": {
                "sample_id": {"type": "STRING"},
                "domain": {"type": "STRING", "enum": list(DOMAINS)},
                "language": {"type": "STRING", "enum": list(LANGUAGES)},
                "scenario": {"type": "STRING"},
                "transcript": {"type": "STRING"},
                "call_summary": {"type": "STRING"},
                "customer_issue": {"type": "STRING"},
                "action_taken": {"type": "STRING"},
                "resolution": {"type": "STRING"},
                "next_steps": {"type": "STRING"},
                "customer_sentiment": {"type": "STRING", "enum": list(SENTIMENT_VALUES)},
                "call_status": {"type": "STRING", "enum": list(CALL_STATUS_VALUES)},
            },
            "required": [
                "sample_id",
                "domain",
                "language",
                "scenario",
                "transcript",
                "call_summary",
                "customer_issue",
                "action_taken",
                "resolution",
                "next_steps",
                "customer_sentiment",
                "call_status",
            ],
        },
    }


def build_prompt(batch: Sequence[CallSpec]) -> str:
    items = []
    for spec in batch:
        noise_rule = (
            "REQUIRED on this call: include fillers ('uh', 'um', 'haan', 'accha', 'matlab', 'actually', 'एक सेकंड'), "
            "at least one interruption ('--' / overlapping restart), and one self-correction "
            "(e.g. correcting a minor wording detail)."
            if spec.include_noise
            else "Keep this call cleaner with light natural conversational pacing (1-2 mild fillers allowed)."
        )
        item_dict: dict[str, Any] = {
            "sample_id": spec.sample_id,
            "domain": spec.domain,
            "language": spec.language,
            "language_rule": LANGUAGE_GUIDANCE[spec.language],
            "target_call_status": spec.call_status,
            "target_end_of_call_sentiment": spec.customer_sentiment,
            "length_rule": LENGTH_GUIDANCE[spec.length_bucket],
            "speech_noise_rule": noise_rule,
            "assigned_entities": {
                "agent_name": spec.agent_name,
                "customer_name": spec.customer_name,
                f"{spec.primary_id_kind}_id": spec.primary_id,
                "amount_inr": spec.amount_inr,
                "date": spec.event_date,
            },
            "scenario_hint": spec.scenario,
        }
        if spec.ticket_id:
            item_dict["assigned_entities"]["ticket_id"] = spec.ticket_id
        items.append(item_dict)

    status_lines = "\n".join(f"- {k}: {v}" for k, v in STATUS_RULES.items())
    return (
        "You are generating realistic synthetic Indian call center transcripts paired with "
        "strictly grounded English wrap-up notes for CallScribe.\n\n"
        "Return a JSON array with exactly one object per requested item below, matching sample_id, "
        "domain, language, customer_sentiment, and call_status.\n\n"
        "Transcript rules:\n"
        "- Format every turn on its own line (separated by an actual newline character) starting with 'Agent:' or 'Customer:'. Never put multiple turns on one line.\n"
        "- Use ONLY each item's assigned_entities (agent_name, customer_name, exact ID, amount_inr if relevant, date if relevant). "
        "DO NOT invent or reuse IDs or names from other items.\n"
        "- Keep ID types strictly matched: ACC-* is ONLY an account ID, ORD-* is ONLY an order ID, POL-* is ONLY a policy ID, TKT-* is ONLY a ticket ID.\n"
        "- SECURITY RULE: Agents NEVER ask customers to read, share, tell, send, or enter OTPs, PINs, passwords, or CVVs. "
        "For auth/reset, have the customer complete it themselves in the official app/IVR or verify non-secret info (name, registered email, order/account/policy ID, city).\n"
        "- Follow each item's speech_noise_rule strictly.\n"
        "- For 'hindi', use everyday spoken Hindi in Devanagari with common English loanwords (avoid stiff formal Hindi).\n"
        "- For 'hinglish', BOTH Agent and Customer MUST use natural Hindi words in MOST turns (not English-only sentences).\n"
        "- For 'english', write natural Indian English.\n\n"
        "English wrap-up note rules:\n"
        "- ALL 7 note fields must be written in clear English, even when the transcript is Hindi or Hinglish.\n"
        "- SENTIMENT RULE: " + SENTIMENT_RULE + " Make the customer's final turns clearly match target_end_of_call_sentiment.\n"
        "- STRICT GROUNDING & TENSE RULE:\n"
        "  * Every single claim in the notes must be explicitly present in the transcript.\n"
        "  * If the agent says 'I will credit / raise / send / create / check', keep it as PLANNED in the notes "
        "(e.g. 'Agent stated they would credit...', 'Agent offered to create a ticket') UNLESS a later turn in the transcript explicitly confirms it was completed!\n"
        "  * If the customer restarts a device themselves, do NOT claim the agent performed a remote reboot.\n"
        "- call_summary: 2-3 complete sentences, grounded strictly in transcript facts.\n"
        "- resolution: ONLY what was actually confirmed completed during the call, or 'Not yet resolved' if unresolved.\n"
        "- next_steps: Preserve the exact stated owner (e.g., Customer, Agent, Fraud team, Billing audit team, Underwriting team), "
        "specific document names (e.g., Aadhaar card, not generic ID proof), and stated timeline from the transcript, or 'None' if none remain.\n"
        "- STATUS RULES (strictly obey):\n"
        f"{status_lines}\n"
        "- CRITICAL: Any handover to another team (including logistics, courier, NOC, fraud, audit, underwriting, senior, supervisor, claims desk) "
        "MUST be 'Escalated', even if also pending. Use 'Pending' ONLY when NO handover occurs.\n\n"
        "Items to generate:\n"
        f"{json.dumps(items, ensure_ascii=False, indent=2)}"
    )


def _protected_tokens_for_spec(spec: CallSpec) -> set[str]:
    tokens: set[str] = set()
    for raw in (spec.agent_name, spec.customer_name, spec.primary_id, spec.ticket_id, spec.event_date):
        if raw:
            tokens.add(raw.lower())
            for part in re.findall(r"[A-Za-z0-9\u0900-\u097f]+", raw):
                tokens.add(part.lower())
    if spec.amount_inr:
        tokens.add(str(spec.amount_inr))
        tokens.add(f"{spec.amount_inr:,}")
    return tokens


def _contains_protected_or_negation(text: str, protected_tokens: set[str]) -> bool:
    for word in re.findall(r"[A-Za-z0-9'\u0900-\u097f-]+", text):
        low = word.lower()
        if low in protected_tokens or low in NEGATION_TOKENS:
            return True
        if any(ch.isdigit() for ch in low):
            return True
    return False


def inject_asr_noise(
    transcript: str,
    spec: CallSpec,
    max_edits: int = 3,
) -> tuple[str, list[dict[str, Any]]]:
    """Apply safe, realistic ASR-style edits ONLY to transcript text.

    Never modifies speaker labels, names, IDs, amounts, dates, numbers, or negations.
    Returns (noisy_transcript, list_of_change_records).
    """
    lines = transcript.splitlines()
    if len(lines) < 2:
        return transcript, []

    rng = random.Random(f"asr:{spec.sample_id}:{spec.primary_id}")
    protected = _protected_tokens_for_spec(spec)
    subs = _HI_ASR_SUBS if spec.language == "hindi" else _EN_ASR_SUBS
    changes: list[dict[str, Any]] = []

    candidate_indices = list(range(len(lines)))
    rng.shuffle(candidate_indices)

    def negation_count(s: str) -> int:
        return sum(
            1
            for tok in re.findall(r"[A-Za-z'\u0900-\u097f]+", s)
            if tok.lower() in NEGATION_TOKENS
        )

    for idx in candidate_indices:
        if len(changes) >= max_edits:
            break
        orig_line = lines[idx]
        match = re.match(r"^(Agent:|Customer:)(\s+)(.+)$", orig_line)
        if not match:
            continue
        label, sep, body = match.group(1), match.group(2), match.group(3)
        new_body = body
        edit_kind = ""

        # 1) Try a safe homophone / colloquial ASR substitution first.
        for src, dst in subs:
            if spec.language == "hindi":
                if src in new_body and not _contains_protected_or_negation(src, protected):
                    cand = new_body.replace(src, dst, 1)
                    if cand != new_body:
                        new_body = cand
                        edit_kind = f"sub:{src}->{dst}"
                        break
            else:
                pat = re.compile(rf"\b{re.escape(src)}\b", re.IGNORECASE)
                m = pat.search(new_body)
                if m and not _contains_protected_or_negation(m.group(0), protected):
                    repl = dst if m.group(0).islower() else dst.capitalize()
                    new_body = new_body[: m.start()] + repl + new_body[m.end() :]
                    edit_kind = f"sub:{m.group(0)}->{repl}"
                    break

        # 2) Otherwise drop trailing punctuation or lowercase leading non-protected word.
        if not edit_kind and len(new_body) > 12:
            if new_body[-1] in ".?!" and not new_body[-2].isdigit():
                new_body = new_body[:-1]
                edit_kind = "drop_trailing_punct"
            elif spec.language == "hindi" and new_body.endswith("।"):
                new_body = new_body[:-1]
                edit_kind = "drop_danda"
            elif spec.language != "hindi":
                first_word_m = re.match(r"^([A-Z][a-z]+)(\b.*)", new_body)
                if first_word_m:
                    first_w = first_word_m.group(1)
                    if not _contains_protected_or_negation(first_w, protected) and first_w != "I":
                        new_body = first_w.lower() + first_word_m.group(2)
                        edit_kind = f"lowercase_start:{first_w}"

        # Safety invariants: speaker label intact, negations intact, protected tokens intact.
        if not edit_kind or new_body == body:
            continue
        if negation_count(new_body) != negation_count(body):
            continue
        # Ensure every protected substring originally in body still appears verbatim in new_body.
        orig_protected_hits = [
            tok for tok in (spec.agent_name, spec.customer_name, spec.primary_id, spec.ticket_id, spec.event_date, str(spec.amount_inr))
            if tok and tok in body
        ]
        if any(tok not in new_body for tok in orig_protected_hits):
            continue

        new_line = f"{label}{sep}{new_body}"
        lines[idx] = new_line
        changes.append(
            {
                "turn_index": idx + 1,
                "kind": edit_kind,
                "before": orig_line,
                "after": new_line,
            }
        )

    return "\n".join(lines), changes


def count_hinglish_hindi_turns(transcript: str) -> dict[str, int]:
    agent_total = agent_hindi = cust_total = cust_hindi = 0
    for raw in transcript.splitlines():
        line = raw.strip()
        if line.startswith("Agent:"):
            agent_total += 1
            words = {w.lower() for w in re.findall(r"[A-Za-z]+", line[6:])}
            if words & ROMAN_HINDI_WORDS:
                agent_hindi += 1
        elif line.startswith("Customer:"):
            cust_total += 1
            words = {w.lower() for w in re.findall(r"[A-Za-z]+", line[9:])}
            if words & ROMAN_HINDI_WORDS:
                cust_hindi += 1
    return {
        "agent_total": agent_total,
        "agent_hindi": agent_hindi,
        "cust_total": cust_total,
        "cust_hindi": cust_hindi,
    }


def validate_record(record: dict[str, Any], expected: CallSpec | None = None) -> list[str]:
    errors: list[str] = []
    required_keys = (
        "sample_id",
        "domain",
        "language",
        "scenario",
        "transcript",
        "call_summary",
        "customer_issue",
        "action_taken",
        "resolution",
        "next_steps",
        "customer_sentiment",
        "call_status",
    )
    for key in required_keys:
        val = record.get(key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"missing or empty field '{key}'")

    if errors:
        return errors

    if record["domain"] not in DOMAINS:
        errors.append(f"invalid domain: {record['domain']!r}")
    if record["language"] not in LANGUAGES:
        errors.append(f"invalid language: {record['language']!r}")

    transcript = record["transcript"]
    lines = [line.strip() for line in transcript.splitlines() if line.strip()]
    has_agent = any(line.startswith("Agent:") for line in lines)
    has_customer = any(line.startswith("Customer:") for line in lines)
    if not has_agent or not has_customer:
        errors.append("transcript must contain both 'Agent:' and 'Customer:' turns")
    if len(lines) < 4:
        errors.append(f"transcript too short ({len(lines)} turns)")

    if record["language"] == "hindi":
        has_devanagari = any("\u0900" <= ch <= "\u097f" for ch in transcript)
        if not has_devanagari:
            errors.append("hindi transcript must contain Devanagari characters")

    if record["language"] == "hinglish":
        stats = count_hinglish_hindi_turns(transcript)
        total = stats["agent_total"] + stats["cust_total"]
        hindi_total = stats["agent_hindi"] + stats["cust_hindi"]
        if total > 0 and hindi_total * 2 <= total:
            errors.append(
                f"hinglish transcript lacks Hindi words in most turns ({hindi_total}/{total})"
            )
        if stats["agent_total"] > 0 and stats["agent_hindi"] * 2 < stats["agent_total"]:
            errors.append(
                f"hinglish agent turns lack Hindi words ({stats['agent_hindi']}/{stats['agent_total']})"
            )
        if stats["cust_total"] > 0 and stats["cust_hindi"] * 2 < stats["cust_total"]:
            errors.append(
                f"hinglish customer turns lack Hindi words ({stats['cust_hindi']}/{stats['cust_total']})"
            )

    # ID-type mismatch checks (ACC for accounts, ORD for orders, POL for policies, TKT for tickets).
    bad_id_patterns = (
        (r"\baccount(?:\s+(?:number|no|id))?\s*(?:is|:)?\s*(?:ORD|POL|TKT)-", "non-ACC ID used as account"),
        (r"\border(?:\s+(?:number|no|id))?\s*(?:is|:)?\s*(?:ACC|POL|TKT)-", "non-ORD ID used as order"),
        (r"\bpolic(?:y|ies)(?:\s+(?:number|no|id))?\s*(?:is|:)?\s*(?:ACC|ORD|TKT)-", "non-POL ID used as policy"),
        (r"\bticket(?:\s+(?:number|no|id))?\s*(?:is|:)?\s*(?:ACC|ORD|POL)-", "non-TKT ID used as ticket"),
    )
    for pat, msg in bad_id_patterns:
        if re.search(pat, transcript, re.IGNORECASE):
            errors.append(f"ID type mismatch: {msg}")

    try:
        summary = CallSummary(
            call_summary=record["call_summary"],
            customer_issue=record["customer_issue"],
            action_taken=record["action_taken"],
            resolution=record["resolution"],
            next_steps=record["next_steps"],
            customer_sentiment=record["customer_sentiment"],
            call_status=record["call_status"],
        )
        summary.validate()
    except ValueError as exc:
        errors.append(str(exc))

    if expected is not None:
        for field_name, exp_val in (
            ("sample_id", expected.sample_id),
            ("domain", expected.domain),
            ("language", expected.language),
            ("call_status", expected.call_status),
            ("customer_sentiment", expected.customer_sentiment),
        ):
            if record[field_name] != exp_val:
                errors.append(
                    f"field '{field_name}' mismatch: got {record[field_name]!r}, expected {exp_val!r}"
                )

    return errors


_SECRET_WORD_RE = re.compile(
    r"\b(otp|o\.t\.p|pin|password|passcode|cvv|mpin|upi\s*pin)\b|ओटीपी|पिन|पासवर्ड|सीवीवी",
    re.IGNORECASE,
)
_ASK_VERB_RE = re.compile(
    r"\b(share|tell|give|read|provide|confirm|send|enter|batao|bataye|batayein|bata\s*dijiye|bata\s*do|bhejo|bhej\s*dijiye|de\s*dijiye)\b|"
    r"बता|बताइए|बताएँ|दीजिए|भेज|शेयर",
    re.IGNORECASE,
)
_NEGATED_SHARE_RE = re.compile(
    r"\b(never|don'?t|do\s+not|mat|kabhi\s+nahi|not\s+ask|won'?t\s+ask|cannot\s+ask|yourself|app\s+mein)\b|"
    r"मत|कभी\s+नहीं|खुद|नहीं\s+मांग|नहीं\s+माँग",
    re.IGNORECASE,
)
_HANDOVER_RE = re.compile(
    r"\b(escalat\w*|hand(?:ed|ing)?\s+over|transfer(?:red|ring)?\s+(?:you|this|the\s+call|the\s+case|to)|"
    r"forward(?:ed|ing)?\s+(?:this|your|the|to)|raised?\s+(?:an?\s+)?(?:internal\s+)?escalation|"
    r"routed?\s+to|assigned?\s+to\s+(?:the\s+)?(?:senior|supervisor|fraud|audit|noc|billing|claims|underwriting|grievance|courier|partner|logistics)|"
    r"logistics\s+team|dispatch\s+team|back[\s-]office(?:\s+team)?|operations\s+team|backend(?:\s+network)?\s+team|"
    r"fraud\s+(?:team|department|desk)|billing\s+audit|regional\s+noc|senior\s+(?:team|claims|desk|support|manager)|"
    r"underwriting\s+team|grievance\s+(?:team|desk)|courier\s+partner|supervisor|network\s+team|rf\s+(?:network\s+)?team|medical\s+audit|"
    r"claims\s+(?:team|desk)|field\s+(?:engineer|team))\b|"
    r"ट्रांसफर|फॉरवर्ड|एस्केलेट|फ्रॉड\s+(?:विभाग|टीम)|वरिष्ठ|दूसरी\s+टीम|अंडरराइटिंग|लॉजिस्टिक्स\s+टीम|एनओसी\s+टीम",
    re.IGNORECASE,
)
_NEGATED_HANDOVER_RE = re.compile(
    r"\b(no\s+(?:team\s+)?handover|without\s+handover|not\s+escalat\w*|no\s+escalation|same\s+(?:support\s+)?(?:team|agent))\b",
    re.IGNORECASE,
)


def flag_record_for_review(record: dict[str, Any]) -> list[str]:
    """Return non-fatal review warnings for OTP/PIN asks and likely status mismatches."""
    flags: list[str] = []
    transcript = record.get("transcript", "")
    status = record.get("call_status", "")
    resolution = record.get("resolution", "")
    action_taken = record.get("action_taken", "")

    agent_lines = [
        line.strip()
        for line in transcript.splitlines()
        if line.strip().startswith("Agent:")
    ]
    for line in agent_lines:
        if _SECRET_WORD_RE.search(line) and _ASK_VERB_RE.search(line):
            if not _NEGATED_SHARE_RE.search(line):
                flags.append(f"possible OTP/PIN/password request in agent turn: {line[:120]!r}")
                break

    combined_notes = f"{transcript}\n{action_taken}\n{resolution}"
    has_handover = False
    for sentence in re.split(r"[\n.!?]+", combined_notes):
        if _HANDOVER_RE.search(sentence) and not _NEGATED_HANDOVER_RE.search(sentence):
            has_handover = True
            break

    if status == "Pending" and has_handover:
        flags.append("likely status mismatch: 'Pending' but handover/escalation language detected")
    if status == "Escalated" and not has_handover:
        flags.append("likely status mismatch: 'Escalated' but no clear handover/escalation language detected")
    if status == "Resolved" and resolution.strip().lower() == "not yet resolved":
        flags.append("likely status mismatch: 'Resolved' but resolution is 'Not yet resolved'")

    return flags


def load_existing_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object in {path} line {line_no}")
            records.append(obj)
    return records


def append_records(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _extract_retry_delay(body_text: str, headers: Any) -> float | None:
    if headers is not None:
        ra = headers.get("Retry-After")
        if ra:
            try:
                return max(1.0, float(ra))
            except ValueError:
                pass
    match = re.search(r'"retryDelay"\s*:\s*"([0-9.]+)s"', body_text)
    if match:
        try:
            return max(1.0, float(match.group(1)))
        except ValueError:
            pass
    return None


def _is_daily_or_billing_error(status_code: int, body_text: str) -> bool:
    lowered = body_text.lower()
    if status_code == 402:
        return True
    quota_markers = (
        "perday",
        "per_day",
        "per day",
        "requestsperday",
        "generaterequestsperday",
        "billing",
        "payment required",
        "quota exceeded for metric",
    )
    return any(marker in lowered for marker in quota_markers)


def load_env_file(env_path: Path = DEFAULT_ENV_FILE) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from a local .env file without mutating os.environ."""
    values: dict[str, str] = {}
    if not env_path.exists():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def resolve_api_key(env_path: Path = DEFAULT_ENV_FILE) -> str | None:
    """Read GEMINI_API_KEY / GOOGLE_API_KEY from env or .env without printing it."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key.strip() or None
    env_vals = load_env_file(env_path)
    key = env_vals.get("GEMINI_API_KEY") or env_vals.get("GOOGLE_API_KEY")
    return key.strip() if key and key.strip() else None


def call_gemini_generate(
    api_key: str,
    model: str,
    prompt: str,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, int]]:
    url = f"{API_BASE}/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.9,
            "responseMimeType": "application/json",
            "responseSchema": build_response_schema(),
        },
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_body = resp.read().decode("utf-8")
            ratelimit_headers = {
                k: v for k, v in resp.headers.items() if "ratelimit" in k.lower() or "quota" in k.lower()
            }
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        err_body = err_body.replace(api_key, "[REDACTED]")
        if _is_daily_or_billing_error(exc.code, err_body):
            raise QuotaExhaustedError(f"HTTP {exc.code}: {err_body[:400]}") from exc
        if exc.code == 429 or 500 <= exc.code < 600:
            retry_after = _extract_retry_delay(err_body, exc.headers)
            raise TransientAPIError(
                f"HTTP {exc.code}: {err_body[:400]}", retry_after=retry_after
            ) from exc
        raise RuntimeError(f"HTTP {exc.code}: {err_body[:400]}") from exc
    except urllib.error.URLError as exc:
        raise TransientAPIError(f"Network error: {exc.reason}") from exc
    except (TimeoutError, OSError) as exc:
        raise TransientAPIError(f"Request timed out or socket error: {exc}") from exc

    parsed = json.loads(raw_body)
    meta = parsed.get("usageMetadata") or {}
    usage = {
        "prompt_tokens": int(meta.get("promptTokenCount") or 0),
        "output_tokens": int(meta.get("candidatesTokenCount") or 0),
        "thoughts_tokens": int(meta.get("thoughtsTokenCount") or 0),
        "total_tokens": int(meta.get("totalTokenCount") or 0),
    }

    candidates = parsed.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {raw_body[:400]}")
    finish_reason = candidates[0].get("finishReason")
    if finish_reason and finish_reason != "STOP":
        print(f"  WARNING: candidate finishReason={finish_reason!r}", file=sys.stderr)
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(part.get("text", "") for part in parts if isinstance(part, dict)).strip()
    if not text:
        raise RuntimeError(f"Gemini returned empty text: {raw_body[:400]}")

    items = json.loads(text)
    if not isinstance(items, list):
        raise RuntimeError(f"Expected JSON array from Gemini, got {type(items).__name__}")
    return items, ratelimit_headers, usage


def format_usage_summary(
    usage_totals: dict[str, int],
    requests_made: int,
    calls_per_request: int = DEFAULT_BATCH_SIZE,
    target_calls: int = 5_000,
    rpd: int = FREE_TIER_RPD,
    rpm: int = FREE_TIER_RPM,
    tpm: int = FREE_TIER_TPM,
) -> str:
    total_requests_needed = (target_calls + calls_per_request - 1) // calls_per_request
    min_days_rpd = total_requests_needed / rpd
    lines = [
        f"Token usage ({requests_made} API request(s)):",
        f"  Prompt tokens:   {usage_totals['prompt_tokens']:,}",
        f"  Output tokens:   {usage_totals['output_tokens']:,}",
        f"  Thoughts tokens: {usage_totals['thoughts_tokens']:,}",
        f"  Total tokens:    {usage_totals['total_tokens']:,}",
    ]
    if requests_made > 0:
        avg_prompt = usage_totals["prompt_tokens"] / requests_made
        avg_total = usage_totals["total_tokens"] / requests_made
        est_minutes_rpm = total_requests_needed / rpm
        est_minutes_tpm = (total_requests_needed * max(avg_total, 1.0)) / tpm
        lines.extend(
            [
                f"  Avg prompt/req:  {avg_prompt:,.1f} | Avg total/req: {avg_total:,.1f}",
                (
                    f"Estimate for {target_calls:,} calls at {calls_per_request} calls/req "
                    f"({total_requests_needed:,} requests, limits RPM={rpm}, TPM={tpm:,}, RPD={rpd}):"
                ),
                f"  By RPD ceiling:  {min_days_rpd:.2f} days (~{int(min_days_rpd) + (1 if min_days_rpd % 1 else 0)} calendar day(s))",
                f"  Compute window:  ~{max(est_minutes_rpm, est_minutes_tpm):.1f} min total active API time",
            ]
        )
    return "\n".join(lines)


def summarize_records(records: Sequence[dict[str, Any]]) -> str:
    domains = Counter(r.get("domain", "?") for r in records)
    langs = Counter(r.get("language", "?") for r in records)
    statuses = Counter(r.get("call_status", "?") for r in records)
    sentiments = Counter(r.get("customer_sentiment", "?") for r in records)
    noisy = sum(1 for r in records if r.get("asr_noise_changes"))
    return (
        f"Total records: {len(records)} (with injected ASR noise: {noisy}/{len(records)})\n"
        f"  Domains:    {dict(sorted(domains.items()))}\n"
        f"  Languages:  {dict(sorted(langs.items()))}\n"
        f"  Statuses:   {dict(sorted(statuses.items()))}\n"
        f"  Sentiments: {dict(sorted(sentiments.items()))}"
    )


def check_jsonl_file(path: Path) -> int:
    if not path.exists():
        print(f"FAIL: file does not exist: {path}", file=sys.stderr)
        return EXIT_ERROR
    records = load_existing_records(path)
    if not records:
        print(f"FAIL: file contains no records: {path}", file=sys.stderr)
        return EXIT_ERROR

    all_errors: list[str] = []
    review_flags: list[str] = []
    seen_ids: set[str] = set()
    for idx, rec in enumerate(records, start=1):
        sid = rec.get("sample_id")
        if sid in seen_ids:
            all_errors.append(f"record #{idx}: duplicate sample_id {sid!r}")
        elif isinstance(sid, str):
            seen_ids.add(sid)
        for err in validate_record(rec):
            all_errors.append(f"record #{idx} ({sid}): {err}")
        for flag in flag_record_for_review(rec):
            review_flags.append(f"record #{idx} ({sid}): {flag}")

    print(summarize_records(records))
    if review_flags:
        print(f"REVIEW FLAGS ({len(review_flags)}):")
        for flag in review_flags:
            print(f"  ! {flag}")
    else:
        print("REVIEW FLAGS (0): none detected.")

    if all_errors:
        print(f"FAIL: {len(all_errors)} validation error(s):", file=sys.stderr)
        for err in all_errors[:50]:
            print(f"  - {err}", file=sys.stderr)
        return EXIT_ERROR

    print(f"PASS: all {len(records)} records validated cleanly.")
    return EXIT_OK


class _RateLimiter:
    """Thread-safe minimum-interval limiter shared across concurrent workers."""

    def __init__(self, min_interval_seconds: float, sleeper: Callable[[float], None] = time.sleep) -> None:
        self._min_interval = max(0.0, min_interval_seconds)
        self._sleeper = sleeper
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        if self._min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            sleep_for = max(0.0, self._next_allowed - now)
            self._next_allowed = max(now, self._next_allowed) + self._min_interval
        if sleep_for > 0:
            self._sleeper(sleep_for)


def run_generation(
    specs: Sequence[CallSpec],
    output_path: Path,
    api_key: str,
    model: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    min_interval_seconds: float = DEFAULT_MIN_INTERVAL_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    max_workers: int = DEFAULT_MAX_WORKERS,
    caller: Callable[[str, str, str], tuple[list[dict[str, Any]], dict[str, str], dict[str, int]]] | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> int:
    if max_workers < 1 or max_workers > MAX_ALLOWED_WORKERS:
        print(
            f"FAIL: --max-workers must be between 1 and {MAX_ALLOWED_WORKERS}, got {max_workers}.",
            file=sys.stderr,
        )
        return EXIT_ERROR

    api_call = caller or (lambda k, m, p: call_gemini_generate(k, m, p, timeout=DEFAULT_TIMEOUT_SECONDS))
    existing = load_existing_records(output_path)
    done_ids = {r["sample_id"] for r in existing if isinstance(r.get("sample_id"), str)}

    pending = [spec for spec in specs if spec.sample_id not in done_ids]
    print(
        f"Plan: {len(specs)} total | {len(done_ids)} already saved | {len(pending)} remaining "
        f"| batch_size={batch_size} | max_workers={max_workers} | timeout={DEFAULT_TIMEOUT_SECONDS:.0f}s | model={model}"
    )
    if not pending:
        return check_jsonl_file(output_path)

    batches = chunk_specs(pending, batch_size)
    limiter = _RateLimiter(min_interval_seconds, sleeper=sleeper)
    state_lock = threading.Lock()
    stop_event = threading.Event()
    quota_hit = threading.Event()
    hard_error = threading.Event()
    total_saved = len(done_ids)
    requests_made = 0
    usage_totals = {
        "prompt_tokens": 0,
        "output_tokens": 0,
        "thoughts_tokens": 0,
        "total_tokens": 0,
    }

    def process_batch(b_idx: int, batch: list[CallSpec]) -> None:
        nonlocal total_saved, requests_made
        if stop_event.is_set():
            return

        prompt = build_prompt(batch)
        spec_by_id = {s.sample_id: s for s in batch}
        print(
            f"[Batch {b_idx}/{len(batches)}] Requesting {len(batch)} call(s): {[s.sample_id for s in batch]}",
            flush=True,
        )

        response_items: list[dict[str, Any]] | None = None
        for attempt in range(1, max_retries + 1):
            if stop_event.is_set():
                return
            limiter.wait()
            if stop_event.is_set():
                return
            try:
                response_items, rl_headers, usage = api_call(api_key, model, prompt)
                with state_lock:
                    requests_made += 1
                    for k in usage_totals:
                        usage_totals[k] += int(usage.get(k, 0))
                print(
                    f"  [Batch {b_idx}] Usage: prompt={usage.get('prompt_tokens', 0):,}, "
                    f"output={usage.get('output_tokens', 0):,}, "
                    f"thoughts={usage.get('thoughts_tokens', 0):,}, "
                    f"total={usage.get('total_tokens', 0):,}",
                    flush=True,
                )
                if rl_headers:
                    print(f"  [Batch {b_idx}] Rate-limit headers: {rl_headers}", flush=True)
                break
            except QuotaExhaustedError as exc:
                quota_hit.set()
                stop_event.set()
                with state_lock:
                    print(
                        f"STOP: Free-tier quota exhausted or billing required. "
                        f"Progress saved ({total_saved}/{len(specs)} records in {output_path}).\n"
                        f"  Details: {exc}\n"
                        f"  Re-run the same command after quota resets to resume.",
                        file=sys.stderr,
                        flush=True,
                    )
                return
            except TransientAPIError as exc:
                if attempt >= max_retries:
                    if "429" in str(exc):
                        quota_hit.set()
                    else:
                        hard_error.set()
                    stop_event.set()
                    with state_lock:
                        print(
                            f"STOP: Exhausted {max_retries} retries on transient error in batch {b_idx}. "
                            f"Progress saved ({total_saved}/{len(specs)} records in {output_path}).\n"
                            f"  Details: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                    return
                wait_s = exc.retry_after if exc.retry_after is not None else (15.0 * attempt)
                print(
                    f"  [Batch {b_idx}] Transient error (attempt {attempt}/{max_retries}): {exc}; sleeping {wait_s:.1f}s",
                    flush=True,
                )
                sleeper(wait_s)

        if response_items is None:
            return

        valid_to_save: list[dict[str, Any]] = []
        skipped_errors: list[str] = []
        seen_in_batch: set[str] = set()
        for item in response_items:
            if not isinstance(item, dict):
                skipped_errors.append(f"non-object item: {type(item).__name__}")
                continue
            sid = item.get("sample_id")
            if sid in seen_in_batch:
                skipped_errors.append(f"duplicate sample_id in batch: {sid!r}")
                continue
            expected = spec_by_id.get(sid) if isinstance(sid, str) else None
            if expected is None:
                skipped_errors.append(f"unexpected sample_id: {sid!r}")
                continue
            item = dict(item)
            if (
                isinstance(item.get("transcript"), str)
                and "\n" not in item["transcript"]
                and "\\n" in item["transcript"]
            ):
                item["transcript"] = item["transcript"].replace("\\n", "\n")

            errs = validate_record(item, expected=expected)
            if errs:
                preview = ""
                if any("turns" in e for e in errs) and isinstance(item.get("transcript"), str):
                    preview = f" [preview={item['transcript'][:100]!r}]"
                skipped_errors.append(f"{sid}: {'; '.join(errs)}{preview}")
                continue

            # Inject safe ASR noise ONLY into transcripts (never notes or protected tokens).
            noise_changes: list[dict[str, Any]] = []
            if expected.include_noise:
                noisy_tx, noise_changes = inject_asr_noise(item["transcript"], expected)
                item["transcript"] = noisy_tx

            item["model"] = model
            item["batch_id"] = expected.batch_id
            item["length_bucket"] = expected.length_bucket
            item["noise_requested"] = expected.include_noise
            item["full_fake_id_requested"] = expected.use_full_fake_id
            item["primary_id"] = expected.primary_id
            if expected.ticket_id:
                item["ticket_id"] = expected.ticket_id
            if noise_changes:
                item["asr_noise_changes"] = noise_changes
            flags = flag_record_for_review(item)
            if flags:
                item["review_flags"] = flags
            valid_to_save.append(item)
            seen_in_batch.add(sid)

        if valid_to_save:
            with state_lock:
                append_records(output_path, valid_to_save)
                total_saved += len(valid_to_save)
                print(
                    f"  [Batch {b_idx}] Saved {len(valid_to_save)} valid record(s) (total: {total_saved}/{len(specs)}).",
                    flush=True,
                )
        if skipped_errors:
            with state_lock:
                print(
                    f"  [Batch {b_idx}] Skipped {len(skipped_errors)} invalid item(s); re-run to fill gaps:",
                    file=sys.stderr,
                    flush=True,
                )
                for msg in skipped_errors:
                    print(f"    - {msg}", file=sys.stderr, flush=True)

    worker_count = min(max_workers, len(batches))
    if worker_count == 1:
        for b_idx, batch in enumerate(batches, start=1):
            process_batch(b_idx, batch)
            if stop_event.is_set():
                break
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = [pool.submit(process_batch, b_idx, batch) for b_idx, batch in enumerate(batches, start=1)]
            for fut in as_completed(futures):
                fut.result()

    if requests_made > 0:
        print(format_usage_summary(usage_totals, requests_made, batch_size))
    if quota_hit.is_set():
        return EXIT_QUOTA_STOP
    if hard_error.is_set():
        return EXIT_ERROR
    return check_jsonl_file(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable free-tier Gemini generator for CallScribe transcripts and notes."
    )
    parser.add_argument(
        "--mode",
        choices=("review", "test10"),
        default="review",
        help="Generation preset: 'review' (20 samples) or 'test10' (10-call batch test).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/samples/review_20_v3.jsonl"),
        help="Output JSONL path (default: data/samples/review_20_v3.jsonl).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Gemini model ID (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Calls requested per API call (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--min-interval-seconds",
        type=float,
        default=DEFAULT_MIN_INTERVAL_SECONDS,
        help=f"Minimum seconds between API requests (default: {DEFAULT_MIN_INTERVAL_SECONDS}).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"Maximum concurrent API requests (1-{MAX_ALLOWED_WORKERS}, default: {DEFAULT_MAX_WORKERS}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Retries per transient 429/5xx error (default: {DEFAULT_MAX_RETRIES}).",
    )
    parser.add_argument(
        "--check-only",
        type=Path,
        default=None,
        help="Validate an existing JSONL file without making any API calls.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.check_only is not None:
        return check_jsonl_file(args.check_only)

    if args.batch_size <= 0:
        print("FAIL: --batch-size must be positive.", file=sys.stderr)
        return EXIT_ERROR

    api_key = resolve_api_key()
    if not api_key:
        print(
            "FAIL: GEMINI_API_KEY (or GOOGLE_API_KEY) is not set in the environment or .env. "
            "Add your free-tier Google AI Studio API key (no billing) to .env and re-run.",
            file=sys.stderr,
        )
        return EXIT_ERROR

    if args.mode == "test10":
        specs = build_test10_specs()
    else:
        specs = build_review_specs(batch_size=args.batch_size, prefix="review_v3")
    return run_generation(
        specs=specs,
        output_path=args.output,
        api_key=api_key,
        model=args.model,
        batch_size=args.batch_size,
        min_interval_seconds=args.min_interval_seconds,
        max_retries=args.max_retries,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    raise SystemExit(main())
