#!/usr/bin/env python3
"""Generate CallScribe synthetic call transcripts and 7-field notes via Gemini free tier.

Uses the Gemini REST API with model ``gemini-3.1-flash-lite`` (no paid services,
no extra SDK dependency). Sends 5 calls per request by default, validates every
record against ``callscribe.schema``, appends progress to the output JSONL after
each completed request so runs can resume cleanly, and stops immediately when a
daily quota or billing error is detected.

Usage:
    export GEMINI_API_KEY="your-free-tier-key"
    python scripts/generate_data.py --mode review --output data/samples/review_20.jsonl

Validate an existing JSONL file without any network calls:
    python scripts/generate_data.py --check-only data/samples/review_20.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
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
        "Everyday spoken Hindi written in Devanagari script with natural common English words "
        "(e.g., ऑर्डर, रिचार्ज, अकाउंट, कार्ड, टिकट, नेटवर्क, बैलेंस, ईमेल — avoid stiff textbook Hindi). "
        "Keep speaker labels as 'Agent:' and 'Customer:'."
    ),
    "hinglish": "Natural code-switched Hinglish (Hindi + English mixed in Latin script, realistic Indian call center speech).",
}

# Hand-balanced 20-sample review plan: 2 batches x 10 calls (or 4 x 5).
# Covers all 5 domains (4 each), 3 languages (6 EN, 6 HI, 8 Hinglish = 30/30/40%),
# all 3 statuses (7 Resolved, 7 Pending, 6 Escalated), all 3 sentiments,
# and all 3 length buckets.
# Pending scenarios explicitly avoid any handover to another team, senior, or partner.
REVIEW_SCENARIO_SEEDS: tuple[tuple[str, str, str, str, str, str], ...] = (
    # Group 1
    ("telecom", "english", "Resolved", "Positive", "short", "Prepaid recharge delayed; same agent refreshed line and data worked live"),
    ("banking", "hindi", "Escalated", "Negative", "medium", "Unauthorized card transaction reported; card blocked and handed to fraud team"),
    ("e-commerce", "hinglish", "Pending", "Neutral", "medium", "Delayed parcel delivery; same support team created internal follow-up ticket, NO handover to courier or senior yet"),
    ("broadband", "english", "Resolved", "Neutral", "long", "Intermittent Wi-Fi drops fixed on call after ONT reboot and Wi-Fi channel change"),
    ("insurance", "hinglish", "Escalated", "Negative", "long", "Cashless hospital claim pre-auth rejected; raised to senior claims desk"),
    ("telecom", "hindi", "Pending", "Negative", "short", "SIM swap KYC incomplete; waiting for customer to submit address proof at store, NO team handover"),
    ("banking", "hinglish", "Resolved", "Positive", "medium", "Netbanking transfer limit updated and confirmed active during the call (no OTP/PIN asked by agent)"),
    ("e-commerce", "english", "Escalated", "Negative", "medium", "Wrong electronic item delivered; return policy exception handed to supervisor"),
    ("broadband", "hindi", "Pending", "Neutral", "short", "Fiber relocation requested; waiting on customer to confirm preferred date, NO handover to engineer yet"),
    ("insurance", "english", "Resolved", "Positive", "medium", "Policy renewal receipt resent to registered email and customer confirmed receipt on call"),
    # Group 2
    ("telecom", "hinglish", "Escalated", "Negative", "long", "Postpaid roaming overcharge dispute raised to billing audit team"),
    ("banking", "english", "Pending", "Neutral", "short", "Home loan NOC requested; waiting for customer to upload final closure letter, same support team owns ticket"),
    ("e-commerce", "hindi", "Resolved", "Positive", "medium", "Coupon discount missing at checkout; difference credited to wallet immediately on call"),
    ("broadband", "hinglish", "Escalated", "Negative", "medium", "Fiber line cut after roadwork; escalated to regional NOC repair team"),
    ("insurance", "hindi", "Pending", "Negative", "long", "Motor claim waiting for customer to upload two remaining bumper photos; NO team handover"),
    ("telecom", "hinglish", "Pending", "Neutral", "medium", "Number portability request waiting for customer to send UPC SMS from their phone; NO team handover"),
    ("banking", "hinglish", "Resolved", "Positive", "short", "Customer guided to reset UPI PIN inside official app themselves (agent NEVER asks for PIN/OTP/password)"),
    ("e-commerce", "hinglish", "Resolved", "Neutral", "long", "Order cancelled before dispatch and confirmation message received during the call"),
    ("broadband", "english", "Pending", "Negative", "long", "Plan downgrade billing check kept open with same support team awaiting tomorrow's invoice run, NO handover"),
    ("insurance", "hindi", "Escalated", "Neutral", "short", "Nominee name correction raised to underwriting team for verification"),
)


TEST10_SCENARIO_SEEDS: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("telecom", "english", "Resolved", "Positive", "short", "Caller ID service activated on prepaid number during call"),
    ("banking", "hindi", "Pending", "Neutral", "medium", "Cheque book dispatch delayed; tracking update awaited from courier"),
    ("e-commerce", "hinglish", "Escalated", "Negative", "long", "Damaged laptop delivered and return window blocked; sent to grievance team"),
    ("broadband", "english", "Pending", "Negative", "medium", "Static IP provisioning stuck after payment; awaiting backend activation"),
    ("insurance", "hindi", "Resolved", "Positive", "short", "Policy soft copy sent to updated email and confirmed received"),
    ("telecom", "hinglish", "Escalated", "Negative", "medium", "Repeated call drops in home area escalated to RF network team"),
    ("banking", "english", "Resolved", "Neutral", "long", "Debit card international usage enabled via OTP verification on call"),
    ("e-commerce", "hindi", "Pending", "Neutral", "short", "Replacement size pickup scheduled; awaiting warehouse stock check"),
    ("broadband", "hinglish", "Resolved", "Positive", "medium", "DNS routing issue fixed after remote router profile push"),
    ("insurance", "hinglish", "Escalated", "Negative", "long", "Reimbursement claim short-paid; escalated to medical audit desk"),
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
) -> list[CallSpec]:
    specs: list[CallSpec] = []
    for idx, (domain, lang, status, sentiment, length, scenario) in enumerate(seeds, start=1):
        batch_id = (idx - 1) // batch_size + 1
        # Mark 70% of calls (>= 60%) for explicit fillers, interruptions, self-corrections & ASR errors.
        include_noise = (idx % 10) not in (3, 7, 9)
        # Mix full (fake) IDs (~40%) and masked IDs (~60%).
        use_full_fake_id = (idx % 5) in (1, 4)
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
            )
        )
    return specs


def build_review_specs(batch_size: int = 10, prefix: str = "review_v2") -> list[CallSpec]:
    return build_specs_from_seeds(REVIEW_SCENARIO_SEEDS, prefix=prefix, batch_size=batch_size)


def build_test10_specs() -> list[CallSpec]:
    return build_specs_from_seeds(TEST10_SCENARIO_SEEDS, prefix="test10", batch_size=10)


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
            "at least one interruption ('--' / overlapping restart), one self-correction (e.g. correcting a date, digit, or word), "
            "and 1-2 realistic ASR-style errors (homophones, minor mishearing, dropped punctuation, or split/merged word)."
            if spec.include_noise
            else "Keep this call cleaner with light natural conversational pacing (1-2 mild fillers allowed)."
        )
        id_rule = (
            "Include at least one full clearly fake alphanumeric ID (e.g., ORD-78241905, TKT-2026-4198, POL-99104823)."
            if spec.use_full_fake_id
            else "Use masked identifiers for sensitive account/card/phone numbers (e.g., ****4821, XXXX-9034)."
        )
        items.append(
            {
                "sample_id": spec.sample_id,
                "domain": spec.domain,
                "language": spec.language,
                "language_rule": LANGUAGE_GUIDANCE[spec.language],
                "target_call_status": spec.call_status,
                "target_customer_sentiment": spec.customer_sentiment,
                "length_rule": LENGTH_GUIDANCE[spec.length_bucket],
                "speech_noise_rule": noise_rule,
                "identifier_rule": id_rule,
                "scenario_hint": spec.scenario,
            }
        )

    status_lines = "\n".join(f"- {k}: {v}" for k, v in STATUS_RULES.items())
    return (
        "You are generating realistic synthetic Indian call center transcripts paired with "
        "strictly grounded English wrap-up notes for CallScribe.\n\n"
        "Return a JSON array with exactly one object per requested item below, matching sample_id, "
        "domain, language, customer_sentiment, and call_status.\n\n"
        "Transcript rules:\n"
        "- Format every turn on its own line (separated by an actual newline character) starting with 'Agent:' or 'Customer:'. Never put multiple turns on one line.\n"
        "- SECURITY RULE: Agents NEVER ask customers to read, share, tell, send, or verify OTPs, PINs, passwords, or CVVs. "
        "If authentication/reset is needed, have the customer complete it themselves in the official app/IVR or verify non-secret info (name, registered email, order ID, city, date of birth).\n"
        "- Vary names widely across calls (avoid repeating Rohan/Priya/Rahul), plus vary IDs, amounts (INR), and dates. Never use real PII.\n"
        "- Follow each item's identifier_rule (some full fake order/ticket/policy IDs, some masked).\n"
        "- Follow each item's speech_noise_rule strictly. At least 60% of calls must sound authentically messy with fillers, interruptions, self-corrections, and ASR-style errors.\n"
        "- For 'hindi', use everyday spoken Hindi in Devanagari with common English loanwords (avoid stiff formal Hindi).\n"
        "- For 'hinglish', mix Hindi and English naturally in Latin script.\n"
        "- For 'english', write natural Indian English.\n\n"
        "English wrap-up note rules:\n"
        "- ALL 7 note fields must be written in clear English, even when the transcript is Hindi or Hinglish.\n"
        "- STRICT GROUNDING: Every single claim in the notes must be explicitly present in the transcript. "
        "Do NOT turn future promises ('I will', 'we will send', 'ticket will be raised') into completed actions ('done', 'sent', 'raised', 'resolved').\n"
        "- call_summary: 2-3 complete sentences, grounded strictly in transcript facts.\n"
        "- resolution: ONLY what was actually completed/fixed during the call, or 'Not yet resolved' if unresolved.\n"
        "- next_steps: Keep the exact stated owner (e.g., Customer, Agent, Fraud team, Billing audit team) and stated timeline from the transcript, or 'None' if none remain.\n"
        "- STATUS RULES (strictly obey):\n"
        f"{status_lines}\n"
        "- IMPORTANT: If an agent transfers, raises, forwards, or hands a ticket/case to ANY other team, senior, supervisor, partner, courier, NOC, fraud, audit, or underwriting desk — the call_status MUST be 'Escalated', even if it is also pending! "
        "Use 'Pending' ONLY when the case stays open with NO handover (e.g., waiting on the customer or the same support team).\n\n"
        "Items to generate:\n"
        f"{json.dumps(items, ensure_ascii=False, indent=2)}"
    )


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
    if any(marker in lowered for marker in quota_markers):
        return True
    return False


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
    r"routed?\s+to|assigned?\s+to\s+(?:the\s+)?(?:senior|supervisor|fraud|audit|noc|billing|claims|underwriting|grievance|courier|partner)|"
    r"fraud\s+(?:team|department|desk)|billing\s+audit|regional\s+noc|senior\s+(?:team|claims|desk|support|manager)|"
    r"underwriting\s+team|grievance\s+(?:team|desk)|courier\s+partner|supervisor|network\s+team|rf\s+team|medical\s+audit)\b|"
    r"ट्रांसफर|फॉरवर्ड|एस्केलेट|फ्रॉड\s+(?:विभाग|टीम)|वरिष्ठ|दूसरी\s+टीम|अंडरराइटिंग",
    re.IGNORECASE,
)
_NEGATED_HANDOVER_RE = re.compile(
    r"\b(no\s+(?:team\s+)?handover|without\s+handover|not\s+escalat\w*|no\s+escalation|same\s+(?:support\s+)?team)\b",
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
        # Never echo API key even if a proxy accidentally reflects it.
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
    return (
        f"Total records: {len(records)}\n"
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
            if (
                isinstance(item.get("transcript"), str)
                and "\n" not in item["transcript"]
                and "\\n" in item["transcript"]
            ):
                item = dict(item)
                item["transcript"] = item["transcript"].replace("\\n", "\n")
            errs = validate_record(item, expected=expected)
            if errs:
                preview = ""
                if any("turns" in e for e in errs) and isinstance(item.get("transcript"), str):
                    preview = f" [preview={item['transcript'][:100]!r}]"
                skipped_errors.append(f"{sid}: {'; '.join(errs)}{preview}")
                continue
            item = dict(item)
            item["model"] = model
            item["batch_id"] = expected.batch_id
            item["length_bucket"] = expected.length_bucket
            item["noise_requested"] = expected.include_noise
            item["full_fake_id_requested"] = expected.use_full_fake_id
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
        default=Path("data/samples/review_20.jsonl"),
        help="Output JSONL path (default: data/samples/review_20.jsonl).",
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
        specs = build_review_specs(batch_size=args.batch_size, prefix="review_v2")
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
