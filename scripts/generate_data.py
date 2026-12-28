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
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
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
    "hindi": "Natural Hindi call center conversation written in Devanagari script (use Agent:/Customer: labels in English).",
    "hinglish": "Natural code-switched Hinglish (Hindi + English mixed in Latin script, realistic Indian call center speech).",
}

# Hand-balanced 20-sample review plan: 4 batches x 5 calls = 20 samples.
# Covers all 5 domains (4 each), 3 languages (6 EN, 6 HI, 8 Hinglish = 30/30/40%),
# all 3 statuses (7 Resolved, 7 Pending, 6 Escalated), all 3 sentiments (6/7/7),
# and all 3 length buckets.
REVIEW_SCENARIO_SEEDS: tuple[tuple[str, str, str, str, str, str], ...] = (
    # Batch 1
    ("telecom", "english", "Resolved", "Positive", "short", "Prepaid recharge succeeded late and data pack activated after refresh"),
    ("banking", "hindi", "Escalated", "Negative", "medium", "Unauthorized card transaction reported; card blocked and handed to fraud team"),
    ("e-commerce", "hinglish", "Pending", "Neutral", "medium", "Delayed parcel delivery; courier pickup confirmed but ETA awaits carrier update"),
    ("broadband", "english", "Resolved", "Neutral", "long", "Intermittent Wi-Fi drops fixed after ONT reboot and channel change"),
    ("insurance", "hinglish", "Escalated", "Negative", "long", "Cashless hospital claim pre-auth rejected; forwarded to senior claims desk"),
    # Batch 2
    ("telecom", "hindi", "Pending", "Negative", "short", "SIM swap KYC verification pending branch document check"),
    ("banking", "hinglish", "Resolved", "Positive", "medium", "Netbanking beneficiary limit updated and confirmed live during call"),
    ("e-commerce", "english", "Escalated", "Negative", "medium", "Wrong electronic item delivered; refund policy exception routed to supervisor"),
    ("broadband", "hindi", "Pending", "Neutral", "short", "New fiber relocation requested; field engineer visit slot not yet confirmed"),
    ("insurance", "english", "Resolved", "Positive", "medium", "Policy renewal receipt resent to registered email and received"),
    # Batch 3
    ("telecom", "hinglish", "Escalated", "Negative", "long", "Postpaid roaming overcharge dispute sent to billing audit team"),
    ("banking", "english", "Pending", "Neutral", "short", "Home loan NOC requested after closure; awaiting back-office clearance"),
    ("e-commerce", "hindi", "Resolved", "Positive", "medium", "Coupon discount missing at checkout; difference refunded as wallet credit"),
    ("broadband", "hinglish", "Escalated", "Negative", "medium", "Fiber line cut after roadwork; escalated to regional NOC repair team"),
    ("insurance", "hindi", "Pending", "Negative", "long", "Motor claim surveyor report delayed; customer waiting for repair approval"),
    # Batch 4
    ("telecom", "hinglish", "Pending", "Neutral", "medium", "Number portability request stuck awaiting donor operator validation"),
    ("banking", "hinglish", "Resolved", "Positive", "short", "UPI PIN reset steps guided and test balance check succeeded"),
    ("e-commerce", "hinglish", "Resolved", "Neutral", "long", "Order cancellation completed before dispatch and refund initiated"),
    ("broadband", "english", "Pending", "Negative", "long", "Plan downgrade billed at old rate; adjustment awaits next billing cycle"),
    ("insurance", "hindi", "Escalated", "Neutral", "short", "Nominee name correction escalated to underwriting team for verification"),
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
            )
        )
    return specs


def build_review_specs() -> list[CallSpec]:
    return build_specs_from_seeds(REVIEW_SCENARIO_SEEDS, prefix="review", batch_size=DEFAULT_BATCH_SIZE)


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
        items.append(
            {
                "sample_id": spec.sample_id,
                "domain": spec.domain,
                "language": spec.language,
                "language_rule": LANGUAGE_GUIDANCE[spec.language],
                "target_call_status": spec.call_status,
                "target_customer_sentiment": spec.customer_sentiment,
                "length_rule": LENGTH_GUIDANCE[spec.length_bucket],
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
        "- Use realistic Indian names/contexts (never real PII, real phone numbers, or real card numbers; use masked tokens like ****1234).\n"
        "- Include natural speech artifacts: fillers ('uh', 'um', 'haan', 'matlab', 'actually', 'एक सेकंड'), "
        "mild interruptions ('--' / overlapping restarts), and occasional realistic ASR-style errors "
        "(homophones, slight mishearings, dropped punctuation, broken words).\n"
        "- Vary wording, openings, pacing, and outcomes across calls.\n"
        "- For 'hindi', write dialogue in Devanagari script.\n"
        "- For 'hinglish', mix Hindi and English naturally in Latin script.\n"
        "- For 'english', write natural Indian English.\n\n"
        "English wrap-up note rules:\n"
        "- ALL 7 note fields must be written in clear English, even when the transcript is Hindi or Hinglish.\n"
        "- Use ONLY facts explicitly stated in the transcript; never invent IDs, amounts, dates, or promises.\n"
        "- call_summary: 2-3 complete sentences.\n"
        "- resolution: exact fix achieved on the call, or 'Not yet resolved' if unresolved.\n"
        "- next_steps: follow-up actions mentioned on the call, or 'None' if none remain.\n"
        "- Status rules:\n"
        f"{status_lines}\n\n"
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


def call_gemini_generate(
    api_key: str,
    model: str,
    prompt: str,
    timeout: float = 180.0,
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
    seen_ids: set[str] = set()
    for idx, rec in enumerate(records, start=1):
        sid = rec.get("sample_id")
        if sid in seen_ids:
            all_errors.append(f"record #{idx}: duplicate sample_id {sid!r}")
        elif isinstance(sid, str):
            seen_ids.add(sid)
        for err in validate_record(rec):
            all_errors.append(f"record #{idx} ({sid}): {err}")

    print(summarize_records(records))
    if all_errors:
        print(f"FAIL: {len(all_errors)} validation error(s):", file=sys.stderr)
        for err in all_errors[:50]:
            print(f"  - {err}", file=sys.stderr)
        return EXIT_ERROR

    print(f"PASS: all {len(records)} records validated cleanly.")
    return EXIT_OK


def run_generation(
    specs: Sequence[CallSpec],
    output_path: Path,
    api_key: str,
    model: str = DEFAULT_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    min_interval_seconds: float = DEFAULT_MIN_INTERVAL_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    caller: Callable[[str, str, str], tuple[list[dict[str, Any]], dict[str, str], dict[str, int]]] | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> int:
    api_call = caller or (lambda k, m, p: call_gemini_generate(k, m, p))
    existing = load_existing_records(output_path)
    done_ids = {r["sample_id"] for r in existing if isinstance(r.get("sample_id"), str)}

    pending = [spec for spec in specs if spec.sample_id not in done_ids]
    print(
        f"Plan: {len(specs)} total | {len(done_ids)} already saved | {len(pending)} remaining "
        f"| batch_size={batch_size} | model={model}"
    )
    if not pending:
        return check_jsonl_file(output_path)

    batches = chunk_specs(pending, batch_size)
    last_request_at = 0.0
    total_saved = len(done_ids)
    requests_made = 0
    usage_totals = {
        "prompt_tokens": 0,
        "output_tokens": 0,
        "thoughts_tokens": 0,
        "total_tokens": 0,
    }

    for b_idx, batch in enumerate(batches, start=1):
        elapsed = time.monotonic() - last_request_at
        if last_request_at > 0 and elapsed < min_interval_seconds:
            sleeper(min_interval_seconds - elapsed)

        prompt = build_prompt(batch)
        spec_by_id = {s.sample_id: s for s in batch}
        print(f"[Batch {b_idx}/{len(batches)}] Requesting {len(batch)} call(s): {[s.sample_id for s in batch]}")

        response_items: list[dict[str, Any]] | None = None
        for attempt in range(1, max_retries + 1):
            last_request_at = time.monotonic()
            try:
                response_items, rl_headers, usage = api_call(api_key, model, prompt)
                requests_made += 1
                for k in usage_totals:
                    usage_totals[k] += int(usage.get(k, 0))
                print(
                    f"  Usage: prompt={usage.get('prompt_tokens', 0):,}, "
                    f"output={usage.get('output_tokens', 0):,}, "
                    f"thoughts={usage.get('thoughts_tokens', 0):,}, "
                    f"total={usage.get('total_tokens', 0):,}"
                )
                if rl_headers:
                    print(f"  Rate-limit headers: {rl_headers}")
                break
            except QuotaExhaustedError as exc:
                print(
                    f"STOP: Free-tier quota exhausted or billing required. "
                    f"Progress saved ({total_saved}/{len(specs)} records in {output_path}).\n"
                    f"  Details: {exc}\n"
                    f"  Re-run the same command after quota resets to resume.",
                    file=sys.stderr,
                )
                if requests_made > 0:
                    print(format_usage_summary(usage_totals, requests_made, batch_size))
                return EXIT_QUOTA_STOP
            except TransientAPIError as exc:
                if attempt >= max_retries:
                    print(
                        f"STOP: Exhausted {max_retries} retries on transient error. "
                        f"Progress saved ({total_saved}/{len(specs)} records in {output_path}).\n"
                        f"  Details: {exc}",
                        file=sys.stderr,
                    )
                    if requests_made > 0:
                        print(format_usage_summary(usage_totals, requests_made, batch_size))
                    return EXIT_QUOTA_STOP if "429" in str(exc) else EXIT_ERROR
                wait_s = exc.retry_after if exc.retry_after is not None else (15.0 * attempt)
                print(f"  Transient error (attempt {attempt}/{max_retries}): {exc}; sleeping {wait_s:.1f}s")
                sleeper(wait_s)

        if response_items is None:
            return EXIT_ERROR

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
            if isinstance(item.get("transcript"), str) and "\n" not in item["transcript"] and "\\n" in item["transcript"]:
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
            valid_to_save.append(item)
            seen_in_batch.add(sid)

        if valid_to_save:
            append_records(output_path, valid_to_save)
            total_saved += len(valid_to_save)
            print(f"  Saved {len(valid_to_save)} valid record(s) (total: {total_saved}/{len(specs)}).")
        if skipped_errors:
            print(f"  Skipped {len(skipped_errors)} invalid item(s); re-run to fill gaps:", file=sys.stderr)
            for msg in skipped_errors:
                print(f"    - {msg}", file=sys.stderr)

    print(format_usage_summary(usage_totals, requests_made, batch_size))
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
        specs = build_review_specs()
    return run_generation(
        specs=specs,
        output_path=args.output,
        api_key=api_key,
        model=args.model,
        batch_size=args.batch_size,
        min_interval_seconds=args.min_interval_seconds,
        max_retries=args.max_retries,
    )


if __name__ == "__main__":
    raise SystemExit(main())
