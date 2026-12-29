#!/usr/bin/env python3
"""Split CallScribe dataset by PROBLEM (not scenario variant) into train/val/test.

All status and outcome variants of the same problem stay strictly in the same
split so validation and test measure generalization to UNSEEN problems.

- For diverse records (``div_<dom>_<p_idx>_<status>_<o_idx>``), problem_key is
  ``div_<dom>_<p_idx>`` (all 6 status/outcome variants grouped together).
- For legacy records (``callscribe_5000.jsonl``), each scenario_key is its own
  distinct problem.

Checks zero problem_key overlap, zero exact duplicate transcripts, and 5-gram
near-duplicates across splits. Asserts validation contains all 3 statuses and
all 3 sentiments.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Sequence

DEFAULT_INPUT = Path("data/generated/callscribe_5000.jsonl")
DEFAULT_OUT_DIR = Path("data/splits")

_DIV_VARIANT_RE = re.compile(r"^(div_[a-z]+_\d+)_(?:res|pen|esc)_\d+$", re.IGNORECASE)


def problem_key_for_record(rec: dict) -> str:
    """Derive canonical problem ID so all status/outcome variants stay together."""
    if rec.get("problem_key"):
        return str(rec["problem_key"])
    sc_key = rec.get("scenario_key") or rec.get("scenario", "")
    if not sc_key:
        raise ValueError(f"Record {rec.get('sample_id')} missing scenario_key/scenario")
    m = _DIV_VARIANT_RE.match(sc_key)
    return m.group(1) if m else sc_key


def normalize_text(text: str) -> str:
    cleaned = re.sub(r"\b(?:Agent|Customer):", " ", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"[^\w\u0900-\u097f]+", " ", cleaned.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def word_shingles(text: str, k: int = 5) -> frozenset[str]:
    words = normalize_text(text).split()
    if len(words) < k:
        return frozenset([" ".join(words)]) if words else frozenset()
    return frozenset(" ".join(words[i : i + k]) for i in range(len(words) - k + 1))


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def split_by_problem(
    records: Sequence[dict],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 20261229,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Stratified split by problem_key within each domain (zero problem overlap)."""
    rng = random.Random(seed)
    by_problem: dict[str, list[dict]] = defaultdict(list)
    by_domain: dict[str, list[str]] = defaultdict(list)
    seen_prob_domain: dict[str, str] = {}

    for rec in records:
        pkey = problem_key_for_record(rec)
        by_problem[pkey].append(rec)
        if pkey not in seen_prob_domain:
            dom = rec["domain"]
            seen_prob_domain[pkey] = dom
            by_domain[dom].append(pkey)

    val_problems: set[str] = set()
    test_problems: set[str] = set()

    for dom in sorted(by_domain):
        probs = sorted(by_domain[dom])
        rng.shuffle(probs)
        n = len(probs)
        if n >= 3:
            n_test = max(1, round(n * test_ratio))
            n_val = max(1, round(n * val_ratio))
            test_problems.update(probs[:n_test])
            val_problems.update(probs[n_test : n_test + n_val])

    train: list[dict] = []
    val: list[dict] = []
    test: list[dict] = []
    for pkey in sorted(by_problem):
        bucket = by_problem[pkey]
        if pkey in test_problems:
            test.extend(bucket)
        elif pkey in val_problems:
            val.extend(bucket)
        else:
            train.extend(bucket)
    return train, val, test


# Backwards-compatible alias
split_by_scenario = split_by_problem


def check_cross_split_duplicates(
    train: Sequence[dict],
    val: Sequence[dict],
    test: Sequence[dict],
    shingle_k: int = 5,
    threshold: float = 0.50,
    max_pairs_report: int = 10,
) -> dict:
    tr_pk = {problem_key_for_record(r) for r in train}
    va_pk = {problem_key_for_record(r) for r in val}
    te_pk = {problem_key_for_record(r) for r in test}
    problem_overlap = (tr_pk & va_pk) | (tr_pk & te_pk) | (va_pk & te_pk)

    tr_sc = {r.get("scenario_key") or r.get("scenario") for r in train}
    va_sc = {r.get("scenario_key") or r.get("scenario") for r in val}
    te_sc = {r.get("scenario_key") or r.get("scenario") for r in test}
    scenario_overlap = (tr_sc & va_sc) | (tr_sc & te_sc) | (va_sc & te_sc)

    def _hash(r: dict) -> str:
        return hashlib.sha256(normalize_text(r["transcript"]).encode("utf-8")).hexdigest()

    tr_h = {_hash(r) for r in train}
    va_h = {_hash(r) for r in val}
    te_h = {_hash(r) for r in test}
    exact_overlap = len((tr_h & va_h) | (tr_h & te_h) | (va_h & te_h))

    split_records = [("train", train), ("val", val), ("test", test)]
    shingles_map: dict[tuple[str, str], frozenset[str]] = {}
    inverted: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for sp_name, rows in split_records:
        for r in rows:
            key = (sp_name, r["sample_id"])
            sh = word_shingles(r["transcript"], k=shingle_k)
            shingles_map[key] = sh
            for s in sh:
                inverted[s].append(key)

    candidate_shared: Counter[tuple[tuple[str, str], tuple[str, str]]] = Counter()
    for _sh, owners in inverted.items():
        if len(owners) > 40:
            continue
        for i in range(len(owners)):
            for j in range(i + 1, len(owners)):
                a, b = owners[i], owners[j]
                if a[0] != b[0]:
                    pair = (a, b) if a < b else (b, a)
                    candidate_shared[pair] += 1

    near_dups: list[dict] = []
    max_sim = 0.0
    for (a, b), shared_cnt in candidate_shared.items():
        if shared_cnt < 3:
            continue
        sim = jaccard_similarity(shingles_map[a], shingles_map[b])
        if sim > max_sim:
            max_sim = sim
        if sim >= threshold:
            near_dups.append(
                {
                    "a": f"{a[0]}:{a[1]}",
                    "b": f"{b[0]}:{b[1]}",
                    "jaccard": round(sim, 4),
                    "shared_shingles": shared_cnt,
                }
            )

    near_dups.sort(key=lambda d: d["jaccard"], reverse=True)
    return {
        "problem_overlap_count": len(problem_overlap),
        "scenario_overlap_count": len(scenario_overlap),
        "exact_cross_split_dups": exact_overlap,
        "shingle_k": shingle_k,
        "near_dup_threshold": threshold,
        "max_cross_split_jaccard": round(max_sim, 4),
        "near_dup_count": len(near_dups),
        "top_near_dups": near_dups[:max_pairs_report],
    }


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summarize_split(name: str, rows: Sequence[dict]) -> dict:
    return {
        "count": len(rows),
        "unique_problems": len({problem_key_for_record(r) for r in rows}),
        "unique_scenarios": len({r.get("scenario_key") or r.get("scenario") for r in rows}),
        "domains": dict(sorted(Counter(r["domain"] for r in rows).items())),
        "languages": dict(sorted(Counter(r["language"] for r in rows).items())),
        "statuses": dict(sorted(Counter(r["call_status"] for r in rows).items())),
        "sentiments": dict(sorted(Counter(r["customer_sentiment"] for r in rows).items())),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split dataset by problem_key and check cross-split near-duplicates.")
    parser.add_argument("--input", type=Path, nargs="+", default=[DEFAULT_INPUT])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--near-dup-threshold", type=float, default=0.50)
    args = parser.parse_args(argv)

    records: list[dict] = []
    for p in args.input:
        if not p.exists():
            continue
        records.extend(json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
    if not records:
        print(f"FAIL: no records loaded from {args.input}", file=sys.stderr)
        return 1

    train, val, test = split_by_problem(
        records, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed
    )
    dup_report = check_cross_split_duplicates(train, val, test, threshold=args.near_dup_threshold)

    write_jsonl(args.out_dir / "train.jsonl", train)
    write_jsonl(args.out_dir / "val.jsonl", val)
    write_jsonl(args.out_dir / "test.jsonl", test)

    report = {
        "inputs": [str(p) for p in args.input],
        "split_unit": "problem_key",
        "total_records": len(records),
        "train": summarize_split("train", train),
        "val": summarize_split("val", val),
        "test": summarize_split("test", test),
        "cross_split_checks": dup_report,
    }
    (args.out_dir / "split_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    expected_statuses = {"Resolved", "Pending", "Escalated"}
    expected_sentiments = {"Positive", "Neutral", "Negative"}
    val_statuses = set(report["val"]["statuses"].keys())
    val_sentiments = set(report["val"]["sentiments"].keys())
    if val_statuses != expected_statuses or val_sentiments != expected_sentiments:
        print(
            f"FAIL: val split missing required statuses/sentiments: "
            f"statuses={val_statuses}, sentiments={val_sentiments}",
            file=sys.stderr,
        )
        return 1

    if dup_report["problem_overlap_count"] > 0 or dup_report["exact_cross_split_dups"] > 0:
        print("FAIL: problem overlap or exact duplicates found across splits!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
