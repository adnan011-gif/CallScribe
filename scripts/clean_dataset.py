#!/usr/bin/env python3
"""Deterministically clean CallScribe JSONL records without any API calls.

Enforces:
1. Trim records to the canonical 5-field schema (drop legacy customer_issue and resolution).
2. Specific known grounding fix for cs_00258 and the 5 remaining cs_* instruction leaks.
3. Date-role fixes where transcript clearly states ordered/expected delivery date.
4. Tense alignment: when agent uses in-progress ('kar raha/rahi hoon', 'bhej raha/rahi hoon',
   'bana raha/rahi hoon', etc.) or planned ('kar dungi/dunga', 'bhej dungi/dunga') phrasing
   WITHOUT a confirming completion phrase for that action, notes are rewritten to in-progress
   or planned phrasing ('is escalating', 'is creating', 'plans to send', etc.) rather than
   past tense. Records that cannot be cleaned safely are dropped and reported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import generate_data as gd  # noqa: E402

_INPROG_ESCALATE_RE = re.compile(
    r"(?:escalat\w*\s+kar\s+rah[ai]\s+hoon|एस्केलेट\s+कर\s+रह[ाी]\s+हूँ)",
    re.IGNORECASE,
)
_DONE_ESCALATE_RE = re.compile(
    r"(?:escalat\w*\s+kar\s+di(?:ya|ye)?\b|have\s+escalated|is\s+escalated|एस्केलेट\s+कर\s+दिया)",
    re.IGNORECASE,
)

_INPROG_FORWARD_RE = re.compile(
    r"(?:forward\s+kar\s+rah[ai]\s+hoon|bhej\s+rah[ai]\s+hoon|भेज\s+रह[ाी]\s+हूँ|फॉरवर्ड\s+कर\s+रह[ाी]\s+हूँ)",
    re.IGNORECASE,
)
_DONE_FORWARD_RE = re.compile(
    r"(?:forward\s+kar\s+di(?:ya|ye)?\b|bhej\s+di(?:ya|ye)?\b|have\s+forwarded|have\s+sent|भेज\s+दिया|फॉरवर्ड\s+कर\s+दिया)",
    re.IGNORECASE,
)

_INPROG_TRANSFER_RE = re.compile(
    r"(?:transfer\s+kar\s+rah[ai]\s+hoon|ट्रांसफर\s+कर\s+रह[ाी]\s+हूँ)",
    re.IGNORECASE,
)
_DONE_TRANSFER_RE = re.compile(
    r"(?:transfer\s+kar\s+di(?:ya|ye)?\b|have\s+transferred|ट्रांसफर\s+कर\s+दिया)",
    re.IGNORECASE,
)

_INPROG_HANDOVER_RE = re.compile(
    r"(?:hand\s*over\s+kar\s+rah[ai]\s+hoon|सौंप\s+रह[ाी]\s+हूँ)",
    re.IGNORECASE,
)
_DONE_HANDOVER_RE = re.compile(
    r"(?:hand\s*over\s+kar\s+di(?:ya|ye)?\b|handed\s+(?:it\s+)?over|सौंप\s+दिया)",
    re.IGNORECASE,
)

_INPROG_CREATE_TKT_RE = re.compile(
    r"(?:ticket\b[^.\n]{0,30}\b(?:bana|create\s+kar|raise\s+kar)\s+rah[ai]\s+hoon|"
    r"request\s+raise\s+kar\s+rah[ai]\s+hoon|"
    r"टिकट\b[^।\n]{0,30}\bबना\s+रह[ाी]\s+हूँ|"
    r"(?:create|raise)\s+kar\s+rah[ai]\s+hoon)",
    re.IGNORECASE,
)
_DONE_CREATE_TKT_RE = re.compile(
    r"(?:ticket\b[^.\n]{0,35}\b(?:bana\s+diya|banaya\s+hai|create\s+kar\s+diya|raise\s+kar\s+diya|created|kar\s+liya)|"
    r"have\s+(?:created|raised)|टिकट\b[^।\n]{0,35}\b(?:बना\s+दिया|बनाया\s+है))",
    re.IGNORECASE,
)

_PLANNED_SEND_RE = re.compile(
    r"(?:bhej\s+dung[ai]\b|भेज\s+दूँगा|भेज\s+दूँगी)",
    re.IGNORECASE,
)

_EXPECTED_DELIVERY_TX_RE = re.compile(
    r"(?:(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December))\s+ko\s+deliver\s+hona\s+tha)",
    re.IGNORECASE,
)
_ORDERED_TX_RE = re.compile(
    r"(?:mangwaya\s+tha\s+(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December))\s+ko|"
    r"(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December))\s+ko\s+(?:order|mangwaya))",
    re.IGNORECASE,
)

# Explicit manual overrides for confirmed factual & instruction-leak fixes from audit.
EXPLICIT_FIXES: dict[str, dict[str, str]] = {
    "cs_00258": {
        "call_summary": (
            "Customer inquired about the status of their cheque book request on ticket TKT-77790598. "
            "Agent informed the customer that the delivery address needs confirmation and stated they "
            "would send the update to the dispatch team once confirmed."
        ),
        "action_taken": (
            "Agent checked ticket TKT-77790598, requested delivery address confirmation, "
            "and stated they will note the address and send it to the dispatch team."
        ),
        "next_steps": (
            "Customer to provide the updated delivery address; Agent plans to update it and "
            "send to the dispatch team, with delivery expected in 5-7 days after update."
        ),
    },
    "cs_00509": {
        "call_summary": (
            "Customer reported a delay in delivery for order ORD-79006377 from 16 May. "
            "Agent created ticket TKT-48125089 and instructed the customer to provide a landmark "
            "by tomorrow to follow up."
        ),
    },
    "cs_00749": {
        "action_taken": "Agent created a support ticket and kept the ticket open for follow-up.",
    },
    "cs_01649": {
        "call_summary": (
            "Customer reported a delayed delivery for order ORD-68880428 from 11 May. "
            "Agent created ticket TKT-62017195 and requested the customer to provide a landmark "
            "by tomorrow to facilitate delivery, keeping the ticket open for follow-up."
        ),
    },
    "cs_02238": {
        "next_steps": "Agent to initiate dispatch within 5 days.",
    },
    "cs_03869": {
        "call_summary": (
            "Customer reported a delay in delivery for order ORD-31163410 placed on 9 July. "
            "The Agent created ticket TKT-20427940 and requested the customer to provide a landmark "
            "by tomorrow for follow-up."
        ),
    },
}


def _rewrite_verb(text: str, pattern: str, replacement: str) -> tuple[str, bool]:
    new_text, count = re.subn(pattern, replacement, text, flags=re.IGNORECASE)
    return new_text, count > 0


def clean_record(record: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    """Clean one record in memory. Returns (cleaned_record_or_None_if_dropped, list_of_changes)."""
    rec = dict(record)
    changes: list[str] = []
    sid = rec.get("sample_id", "")

    # 1. Explicit verified audit fixes (cs_00258 + 5 cs_* instruction-leak fixes).
    if sid in EXPLICIT_FIXES:
        for k, v in EXPLICIT_FIXES[sid].items():
            if rec.get(k) != v:
                rec[k] = v
                changes.append(f"explicit_fix:{k}")

    # 2. Trim legacy removed fields (5-field schema: drop customer_issue & resolution).
    for removed_key in ("customer_issue", "resolution"):
        if removed_key in rec:
            del rec[removed_key]
            changes.append(f"trimmed_field:{removed_key}")

    tx = rec.get("transcript", "")
    agent_tx = "\n".join(line for line in tx.splitlines() if line.strip().startswith("Agent:"))

    # 3. Date-role fixes (keep exact meaning: expected delivery vs ordered on).
    exp_m = _EXPECTED_DELIVERY_TX_RE.search(tx)
    if exp_m:
        date_str = exp_m.group(1)
        for field in ("call_summary",):
            val = rec.get(field, "")
            for bad_pat in (
                rf"(?:placed|ordered|marked\s+(?:as\s+)?delivered|delivered)\s+on\s+{re.escape(date_str)}",
            ):
                new_val, hit = _rewrite_verb(val, bad_pat, f"expected for delivery on {date_str}")
                if hit:
                    rec[field] = new_val
                    changes.append(f"date_expected:{field}")
            # Special wording seen in cs_00095 ("placed on 16 May, was marked delivered")
            if f"placed on {date_str}" in rec.get(field, ""):
                rec[field] = rec[field].replace(f"placed on {date_str}", f"expected for delivery on {date_str}")
                changes.append(f"date_expected_placed:{field}")

    ord_m = _ORDERED_TX_RE.search(tx)
    if ord_m:
        date_str = ord_m.group(1) or ord_m.group(2)
        for field in ("call_summary",):
            val = rec.get(field, "")
            new_val, hit = _rewrite_verb(
                val,
                rf"(?:marked\s+(?:as\s+)?)?delivered\s+on\s+{re.escape(date_str)}",
                f"ordered on {date_str}",
            )
            if hit:
                rec[field] = new_val
                changes.append(f"date_ordered:{field}")

    # 4. Per-verb tense alignment for in-progress ('kar raha/rahi hoon') and planned ('kar dungi/dunga').
    verb_rules = (
        ("escalate", _INPROG_ESCALATE_RE, _DONE_ESCALATE_RE, [
            (r"\band escalated (?:it |the case |the issue |the ticket |the matter )?to\b", "and is escalating it to"),
            (r"\bAgent escalated\b", "Agent is escalating"),
            (r"\bthe agent escalated\b", "the agent is escalating"),
            (r"\bescalated (?:the |this |it )", "is escalating "),
        ]),
        ("forward", _INPROG_FORWARD_RE, _DONE_FORWARD_RE, [
            (r"\band forwarded (?:it |the case |the issue |the request )?to\b", "and is forwarding it to"),
            (r"\bAgent forwarded\b", "Agent is forwarding"),
            (r"\bthe agent forwarded\b", "the agent is forwarding"),
        ]),
        ("transfer", _INPROG_TRANSFER_RE, _DONE_TRANSFER_RE, [
            (r"\band transferred (?:it |the case |the issue |the call )?to\b", "and is transferring it to"),
            (r"\bAgent transferred\b", "Agent is transferring"),
            (r"\bthe agent transferred\b", "the agent is transferring"),
        ]),
        ("handover", _INPROG_HANDOVER_RE, _DONE_HANDOVER_RE, [
            (r"\band handed (?:it |the case |the issue )?over to\b", "and is handing it over to"),
            (r"\bAgent handed (?:it |the case )?over to\b", "Agent is handing it over to"),
            (r"\bhanded (?:the case |it )?to\b", "is handing it to"),
        ]),
        ("create_tkt", _INPROG_CREATE_TKT_RE, _DONE_CREATE_TKT_RE, [
            (r"\bAgent created ticket\b", "Agent is creating ticket"),
            (r"\bthe agent created ticket\b", "the agent is creating ticket"),
            (r"\bAgent created (?:a )?ticket\b", "Agent is creating a ticket"),
            (r"\bthe agent created (?:a )?ticket\b", "the agent is creating a ticket"),
            (r"\bAgent created (TKT-\d+)\b", r"Agent is creating \1"),
            (r"\bAgent raised (?:a )?(?:ticket|request)\b", "Agent is raising a request"),
        ]),
    )
    for tag, inprog_re, done_re, rewrites in verb_rules:
        if inprog_re.search(agent_tx) and not done_re.search(agent_tx):
            for field in ("call_summary", "action_taken"):
                val = rec.get(field, "")
                for pat, repl in rewrites:
                    val, hit = _rewrite_verb(val, pat, repl)
                    if hit:
                        changes.append(f"tense_{tag}:{field}")
                rec[field] = val

    # Planned 'bhej dungi/dunga' without completion
    if _PLANNED_SEND_RE.search(agent_tx) and not _DONE_FORWARD_RE.search(agent_tx):
        for field in ("call_summary", "action_taken"):
            val = rec.get(field, "")
            new_val, hit = _rewrite_verb(val, r"\bAgent sent\b", "Agent stated they will send")
            if hit:
                rec[field] = new_val
                changes.append(f"tense_planned_send:{field}")

    # 5. Re-validate against strict schema + grounding rules; drop if invalid.
    errs = gd.validate_record(rec)
    if errs:
        return None, [f"dropped:{'; '.join(errs)}"]

    # Refresh review flags cleanly.
    flags = gd.flag_record_for_review(rec)
    if flags:
        rec["review_flags"] = flags
    else:
        rec.pop("review_flags", None)

    return rec, changes


def clean_file(path: Path) -> dict[str, Any]:
    rows = gd.load_existing_records(path)
    cleaned: list[dict[str, Any]] = []
    modified_ids: list[str] = []
    dropped: list[tuple[str, list[str]]] = []
    change_counts: dict[str, int] = {}

    for rec in rows:
        sid = rec.get("sample_id", "?")
        out_rec, changes = clean_record(rec)
        if out_rec is None:
            dropped.append((sid, changes))
            continue
        cleaned.append(out_rec)
        if changes:
            modified_ids.append(sid)
            for c in changes:
                key = c.split(":", 1)[0]
                change_counts[key] = change_counts.get(key, 0) + 1

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for rec in cleaned:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(path)

    return {
        "input_count": len(rows),
        "output_count": len(cleaned),
        "modified_count": len(modified_ids),
        "dropped": dropped,
        "change_counts": dict(sorted(change_counts.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean CallScribe JSONL records deterministically.")
    parser.add_argument("path", type=Path, help="JSONL file to clean in place.")
    args = parser.parse_args(argv)
    report = clean_file(args.path)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return gd.check_jsonl_file(args.path)


if __name__ == "__main__":
    raise SystemExit(main())
