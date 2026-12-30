#!/usr/bin/env python3
"""Deterministic, zero-API training-only augmenter for CallScribe v4.

Consistently varies ID formats, company/brand names, amounts, dates, timelines,
and greetings in BOTH the transcript and its 5-field English notes so grounding
stays 100% exact while breaking overfitting to fixed templates.

STRICTLY refuses val.jsonl, test.jsonl, or anything under handwritten_test/.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from callscribe.inference import check_quality_flags  # noqa: E402

NOTE_FIELDS = ("call_summary", "action_taken", "next_steps")

DOMAIN_BRANDS: dict[str, list[str]] = {
    "telecom": ["VayuTel", "AirLink", "ClearCall", "BharatSim", "SkyTone"],
    "banking": ["Apex Bank", "TrustBank", "MetroBank", "SafeRupee Bank", "CrestBank"],
    "e-commerce": ["QuickMart", "BazaarNow", "CartEasy", "SnapBuy", "DealDrop"],
    "broadband": ["FiberPlus", "WaveLink", "ZoomFiber", "NetGrid", "BeamLink"],
    "insurance": ["ShieldLife", "MetroCare Insurance", "SafeGuard", "SureCover", "CareFirst"],
}

# Realistic non-hyphenated and varied ID prefixes per CallScribe canonical prefix.
# Explicitly excludes prefixes from the 3 regression calls (SK, FN, TXN, CMP).
ID_PREFIX_POOL: dict[str, list[tuple[str, int]]] = {
    "ACC": [("AC", 6), ("SB", 7), ("ACC", 6), ("ACCT", 5), ("AB", 6)],
    "ORD": [("QM", 6), ("ORD", 6), ("OD", 7), ("INV", 6), ("BN", 6)],
    "POL": [("PL", 6), ("INS", 6), ("POL", 6), ("SC", 6), ("CG", 7)],
    "TKT": [("SR", 6), ("TKT", 6), ("REQ", 6), ("REF", 6), ("TK", 5)],
}

RANDOM_AMOUNTS: list[int] = [
    249, 399, 549, 699, 799, 899, 1050, 1299, 1499, 1650, 1799, 2199,
    2349, 2750, 3199, 3499, 4200, 4500, 5250, 6150, 7499, 8900, 12500,
    15800, 19400, 22600,
]

MONTH_PAIRS: list[tuple[str, str]] = [
    ("January", "जनवरी"),
    ("February", "फरवरी"),
    ("March", "मार्च"),
    ("April", "अप्रैल"),
    ("May", "मई"),
    ("June", "जून"),
    ("July", "जुलाई"),
    ("August", "अगस्त"),
    ("September", "सितंबर"),
    ("October", "अक्टूबर"),
    ("November", "नवंबर"),
    ("December", "दिसंबर"),
]
EN_TO_HI_MONTH = {en.lower(): hi for en, hi in MONTH_PAIRS}
HI_TO_EN_MONTH = {hi: en for en, hi in MONTH_PAIRS}

TIMELINE_SWAPS: list[tuple[str, str, str]] = [
    # (source_en_pattern, new_en, new_hi_for_tx)
    (r"\b48 hours\b", "24 hours", "24 घंटे"),
    (r"\b48 hours\b", "36 hours", "36 घंटे"),
    (r"\b48 hours\b", "72 hours", "72 घंटे"),
    (r"\b48 hours\b", "2 to 3 working days", "2 से 3 कार्य दिवस"),
    (r"\b24 hours\b", "48 hours", "48 घंटे"),
    (r"\b24 hours\b", "2 working days", "2 कार्य दिवस"),
    (r"\b2 business days\b", "3 to 5 working days", "3 से 5 कार्य दिवस"),
    (r"\b2 business days\b", "2 working days", "2 कार्य दिवस"),
    (r"\b2 business days\b", "3 days", "3 दिन"),
    (r"\b3 business days\b", "3 to 5 working days", "3 से 5 कार्य दिवस"),
    (r"\b5-7 days\b", "3 to 5 working days", "3 से 5 कार्य दिवस"),
    (r"\b5-7 business days\b", "4 to 6 business days", "4 से 6 कार्य दिवस"),
    (r"\b5 days\b", "3 days", "3 दिन"),
]

GREETING_TEMPLATES: dict[str, list[str]] = {
    "english": [
        "Good morning, thank you for calling {brand}. How may I help you?",
        "Good afternoon, welcome to {brand} customer support. How can I assist you today?",
        "Hello, you've reached {brand} support. What can I help you with?",
        "Hi there, thank you for contacting {brand}. Please tell me your issue.",
    ],
    "hindi": [
        "नमस्कार! {brand} कस्टमर सपोर्ट में आपका स्वागत है। बताइए, मैं आपकी क्या सहायता कर सकता हूँ?",
        "नमस्ते, {brand} हेल्पडेस्क में आपका स्वागत है। कहिए, आज मैं आपकी क्या मदद करूँ?",
        "हेलो, {brand} सपोर्ट से बोल रहा हूँ। आपकी क्या समस्या है?",
    ],
    "hinglish": [
        "Hello sir, welcome to {brand} customer support. Bataiye kaise help kar sakta hoon?",
        "Namaste, {brand} support mein aapka swagat hai. Haan ji, kya issue aa raha hai?",
        "Good afternoon, thank you for calling {brand}. Batayein main aapki kya madad kar sakta hoon?",
    ],
}

_CANONICAL_ID_RE = re.compile(r"\b(ACC|ORD|POL|TKT)-(\d{4,12})\b")
_MASKED_ID_RE = re.compile(r"\*{4}(\d{4})\b")
_AMOUNT_NUM_RE = re.compile(
    r"(?:(₹|Rs\.?|INR)\s*([0-9][0-9,]{1,8}))|(([0-9][0-9,]{1,8})\s*(INR|Rs\.?|rupees?|रुपये|रुपए|रु\.?))",
    re.IGNORECASE,
)
_EN_MONTH_ALT = "|".join(en for en, _ in MONTH_PAIRS)
_HI_MONTH_ALT = "|".join(hi for _, hi in MONTH_PAIRS)
_EN_DATE_RE = re.compile(rf"\b(\d{{1,2}})\s+({_EN_MONTH_ALT})\b", re.IGNORECASE)
_HI_DATE_RE = re.compile(rf"(?<![\w\u0900-\u097f])(\d{{1,2}})\s+({_HI_MONTH_ALT})(?![\w\u0900-\u097f])")

_GENERIC_SUPPORT_RE = re.compile(
    r"\b(?:bank|banking|telecom|broadband|e-commerce|ecommerce|insurance)\s+support\b",
    re.IGNORECASE,
)


def _format_amount(num: int, use_comma: bool) -> str:
    return f"{num:,}" if use_comma else str(num)


def _replace_amount_with_map(text: str, amt_map: dict[str, int], force_comma: bool) -> str:
    def _sub(m: re.Match[str]) -> str:
        if m.group(1) and m.group(2):
            prefix, raw = m.group(1), m.group(2)
            key = raw.replace(",", "")
            if key not in amt_map:
                return m.group(0)
            new_s = _format_amount(amt_map[key], force_comma or ("," in raw))
            return f"{prefix} {new_s}" if prefix != "₹" else f"{prefix}{new_s}"
        if m.group(3) and m.group(4) and m.group(5):
            raw, unit = m.group(4), m.group(5)
            key = raw.replace(",", "")
            if key not in amt_map:
                return m.group(0)
            new_s = _format_amount(amt_map[key], force_comma or ("," in raw))
            return f"{new_s} {unit}"
        return m.group(0)

    return _AMOUNT_NUM_RE.sub(_sub, text)


def _augment_single_record(record: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], list[str]]:
    """Create one consistently augmented copy of a single training record."""
    rec = dict(record)
    tx = rec["transcript"]
    notes = {k: str(rec.get(k, "")) for k in NOTE_FIELDS}
    edits: list[str] = []

    domain = rec.get("domain", "banking")
    lang = rec.get("language", "english")
    brand = rng.choice(DOMAIN_BRANDS.get(domain, DOMAIN_BRANDS["banking"]))

    # 1. Varied ID formats (consistently applied to transcript AND all note fields).
    id_map: dict[str, str] = {}
    used_new_ids: set[str] = set()
    all_ids = sorted(set(m.group(0) for m in _CANONICAL_ID_RE.finditer(tx)))
    for old_id in all_ids:
        prefix, _digits = old_id.split("-", 1)
        new_pref, n_digits = rng.choice(ID_PREFIX_POOL[prefix])
        # Keep 15% hyphenated with varied prefix, 85% realistic non-hyphenated (e.g. SK789456, FN45219).
        sep = "-" if rng.random() < 0.15 else ""
        while True:
            new_num = str(rng.randint(10 ** (n_digits - 1), 10**n_digits - 1))
            cand = f"{new_pref}{sep}{new_num}"
            if cand not in used_new_ids:
                used_new_ids.add(cand)
                id_map[old_id] = cand
                break

    for old_id, new_id in id_map.items():
        pat = re.compile(rf"\b{re.escape(old_id)}\b")
        tx = pat.sub(new_id, tx)
        for k in notes:
            notes[k] = pat.sub(new_id, notes[k])
        edits.append(f"id:{old_id}->{new_id}")

    # Also occasionally vary ****XXXX masked digits consistently.
    masked = sorted(set(m.group(0) for m in _MASKED_ID_RE.finditer(tx)))
    for old_m in masked:
        new_m = f"****{rng.randint(1000, 9999)}"
        tx = tx.replace(old_m, new_m)
        for k in notes:
            notes[k] = notes[k].replace(old_m, new_m)
        edits.append(f"masked:{old_m}->{new_m}")

    # 2. Brand / greeting variation on the opening Agent turn (never alters notes).
    lines = tx.splitlines()
    if lines and lines[0].lstrip().startswith("Agent:"):
        new_greeting = rng.choice(GREETING_TEMPLATES.get(lang, GREETING_TEMPLATES["english"])).format(brand=brand)
        lines[0] = f"Agent: {new_greeting}"
        edits.append(f"greeting_brand:{brand}")
    if len(lines) > 1:
        rest = "\n".join(lines[1:])
        if _GENERIC_SUPPORT_RE.search(rest):
            rest = _GENERIC_SUPPORT_RE.sub(f"{brand} support", rest)
            edits.append(f"brand_mention:{brand}")
        tx = "\n".join([lines[0], rest])
    else:
        tx = "\n".join(lines)

    # 3. Consistent amount variation across transcript AND notes.
    tx_amounts: set[str] = set()
    for m in _AMOUNT_NUM_RE.finditer(tx):
        raw = m.group(2) or m.group(4)
        if raw:
            tx_amounts.add(raw.replace(",", ""))
    if tx_amounts:
        amt_map: dict[str, int] = {}
        for old_amt in sorted(tx_amounts):
            new_amt = rng.choice([a for a in RANDOM_AMOUNTS if str(a) != old_amt])
            amt_map[old_amt] = new_amt
        use_comma = rng.random() < 0.6
        tx = _replace_amount_with_map(tx, amt_map, force_comma=use_comma)
        for k in notes:
            notes[k] = _replace_amount_with_map(notes[k], amt_map, force_comma=use_comma)
        for old_a, new_a in amt_map.items():
            edits.append(f"amount:{old_a}->{new_a}")

    # 4. Consistent date variation (English & Hindi Devanagari kept in sync!).
    found_dates: set[tuple[str, str]] = set()  # (day_str, en_month_lower)
    for m in _EN_DATE_RE.finditer(tx):
        found_dates.add((str(int(m.group(1))), m.group(2).lower()))
    for m in _HI_DATE_RE.finditer(tx):
        en_mon = HI_TO_EN_MONTH[m.group(2)].lower()
        found_dates.add((str(int(m.group(1))), en_mon))

    if found_dates:
        date_map: dict[tuple[str, str], tuple[str, str, str]] = {}
        for old_day, old_en_low in sorted(found_dates):
            new_en, new_hi = rng.choice(MONTH_PAIRS)
            new_day = str(rng.randint(1, 28))
            while new_day == old_day and new_en.lower() == old_en_low:
                new_day = str(rng.randint(1, 28))
            date_map[(old_day, old_en_low)] = (new_day, new_en, new_hi)

        def _sub_en_date(m: re.Match[str]) -> str:
            key = (str(int(m.group(1))), m.group(2).lower())
            if key not in date_map:
                return m.group(0)
            nd, nen, _nhi = date_map[key]
            return f"{nd} {nen}"

        def _sub_hi_date(m: re.Match[str]) -> str:
            key = (str(int(m.group(1))), HI_TO_EN_MONTH[m.group(2)].lower())
            if key not in date_map:
                return m.group(0)
            nd, _nen, nhi = date_map[key]
            return f"{nd} {nhi}"

        tx = _EN_DATE_RE.sub(_sub_en_date, tx)
        tx = _HI_DATE_RE.sub(_sub_hi_date, tx)
        for k in notes:
            notes[k] = _EN_DATE_RE.sub(_sub_en_date, notes[k])
            notes[k] = _HI_DATE_RE.sub(_sub_hi_date, notes[k])
        for (od, om), (nd, nen, _nhi) in date_map.items():
            edits.append(f"date:{od} {om.title()}->{nd} {nen}")

    # 5. Consistent timeline variation across transcript AND notes.
    rng_swaps = list(TIMELINE_SWAPS)
    rng.shuffle(rng_swaps)
    for pat_s, new_en, new_hi in rng_swaps:
        pat = re.compile(pat_s, re.IGNORECASE)
        if pat.search(tx) and any(pat.search(notes[k]) for k in notes):
            tx = pat.sub(new_hi if lang == "hindi" else new_en, tx)
            for k in notes:
                notes[k] = pat.sub(new_en, notes[k])
            edits.append(f"timeline:{pat_s}->{new_en}")
            break  # one clean timeline swap per call

    rec["sample_id"] = f"{record['sample_id']}_aug1"
    rec["transcript"] = tx
    for k in NOTE_FIELDS:
        rec[k] = notes[k]
    rec["augmented_from"] = record["sample_id"]
    return rec, edits


def augment_training_file(
    input_path: Path,
    output_path: Path,
    include_original: bool = True,
    seed: int = 20261230,
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any], list[str]]]]:
    """Augment training JSONL only; strictly refuses val, test, regression_calls, or handwritten_test."""
    low = str(input_path).lower()
    if any(bad in low for bad in ("val.jsonl", "test.jsonl", "handwritten_test", "regression_calls")):
        raise ValueError(f"REFUSED: only training data may be augmented, got {input_path}")

    rng = random.Random(seed)
    rows = [json.loads(l) for l in input_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_rows: list[dict[str, Any]] = []
    pairs: list[tuple[dict[str, Any], dict[str, Any], list[str]]] = []
    grounding_errors = 0

    for orig in rows:
        if include_original:
            out_rows.append(orig)
        aug, edits = _augment_single_record(orig, rng)
        flags = check_quality_flags(
            aug["transcript"],
            {
                "Call Summary": aug["call_summary"],
                "Action Taken": aug["action_taken"],
                "Next Steps": aug["next_steps"],
            },
        )
        if flags.ungrounded_ids or flags.ungrounded_amounts or flags.ungrounded_dates:
            grounding_errors += 1
            continue
        out_rows.append(aug)
        pairs.append((orig, aug, edits))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"Augmented {input_path} ({len(rows)} rows) -> {output_path} ({len(out_rows)} rows; "
        f"{len(pairs)} augmented kept, {grounding_errors} dropped on grounding check)"
    )
    return out_rows, pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Augment CallScribe training split deterministically.")
    parser.add_argument("--input", type=Path, default=Path("data/splits/train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/splits/train_augmented.jsonl"))
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--show-examples", type=int, default=0)
    args = parser.parse_args(argv)

    _rows, pairs = augment_training_file(args.input, args.output, include_original=True, seed=args.seed)
    if args.show_examples > 0:
        # Pick balanced EN/HI/Hinglish examples that hit rich edits (ID + amount/date/timeline + greeting).
        rich = [p for p in pairs if len(p[2]) >= 4]
        chosen: list[tuple[dict, dict, list[str]]] = []
        for lang, q in (("english", 3), ("hindi", 3), ("hinglish", 4)):
            lang_pool = [p for p in rich if p[0].get("language") == lang][:q]
            chosen.extend(lang_pool)
        chosen = chosen[: args.show_examples]
        for idx, (orig, aug, edits) in enumerate(chosen, 1):
            print("=" * 76)
            print(f"EXAMPLE #{idx:02d} | {orig['sample_id']} -> {aug['sample_id']} | {orig['domain']} | {orig['language']}")
            print(f"  Edits: {edits}")
            print(f"  ORIG TX[0]: {orig['transcript'].splitlines()[0]}")
            print(f"  AUG  TX[0]: {aug['transcript'].splitlines()[0]}")
            print(f"  ORIG SUMMARY: {orig['call_summary']}")
            print(f"  AUG  SUMMARY: {aug['call_summary']}")
            if orig["action_taken"] != aug["action_taken"]:
                print(f"  ORIG ACTION:  {orig['action_taken']}")
                print(f"  AUG  ACTION:  {aug['action_taken']}")
            if orig["next_steps"] != aug["next_steps"]:
                print(f"  ORIG NEXT:    {orig['next_steps']}")
                print(f"  AUG  NEXT:    {aug['next_steps']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
