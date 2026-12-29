#!/usr/bin/env python3
"""Split CallScribe dataset by scenario_key into train/val/test and check cross-split duplicates.

Guarantees zero scenario_key overlap between splits, checks exact transcript
duplicates, and checks near-duplicate transcripts across splits using word
shingle Jaccard similarity.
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


def normalize_text(text: str) -> str:
    # Strip speaker labels & punctuation noise to catch paraphrased/noisy near-dups.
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


def split_by_scenario(
    records: Sequence[dict],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 20261229,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Stratified split by scenario_key balancing BOTH domain and call_status (zero overlap)."""
    rng = random.Random(seed)
    by_scenario: dict[str, list[dict]] = defaultdict(list)
    scenario_meta: dict[str, tuple[str, str]] = {}

    for rec in records:
        key = rec.get("scenario_key") or rec.get("scenario", "")
        if not key:
            raise ValueError(f"Record {rec.get('sample_id')} missing scenario_key/scenario")
        by_scenario[key].append(rec)
        if key not in scenario_meta:
            scenario_meta[key] = (rec["domain"], rec["call_status"])

    # Group scenarios by (domain, call_status) so val and test contain every status across domains.
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for sc_key, meta in scenario_meta.items():
        groups[meta].append(sc_key)

    val_scenarios: set[str] = set()
    test_scenarios: set[str] = set()
    domains = sorted({d for d, _ in groups})
    statuses = sorted({s for _, s in groups})
    n_total = len(scenario_meta)
    target_val = max(len(statuses), round(n_total * val_ratio)) if n_total >= 9 else 0
    target_test = max(len(statuses), round(n_total * test_ratio)) if n_total >= 9 else 0

    # Shuffle inside each (domain, status) group.
    for meta in sorted(groups):
        groups[meta].sort()
        rng.shuffle(groups[meta])

    # Build a balanced rotating pick list covering every (domain, status) cell evenly.
    def _pick(target: int, dest: set[str], offset: int) -> None:
        if target <= 0:
            return
        pool = [
            (d, statuses[(i + offset) % len(statuses)])
            for i, d in enumerate(domains * 3)
        ]
        # Guarantee each status appears roughly target // len(statuses) times across all domains.
        st_idx = 0
        while len(dest) < target:
            picked_any = False
            for d_i in range(len(domains)):
                if len(dest) >= target:
                    break
                dom = domains[(d_i + st_idx) % len(domains)]
                st = statuses[(d_i + st_idx + offset) % len(statuses)]
                cands = [sc for sc in groups.get((dom, st), []) if sc not in val_scenarios and sc not in test_scenarios]
                if cands:
                    dest.add(cands[0])
                    picked_any = True
            st_idx += 1
            if not picked_any:
                # Fallback if a specific (domain, status) cell ran dry.
                for meta in sorted(groups):
                    if len(dest) >= target:
                        break
                    cands = [sc for sc in groups[meta] if sc not in val_scenarios and sc not in test_scenarios]
                    if cands:
                        dest.add(cands[0])
                break

    if len(domains) >= 2 and len(statuses) >= 2 and n_total >= 12:
        _pick(target_test, test_scenarios, offset=0)
        _pick(target_val, val_scenarios, offset=1)
    else:
        for meta in sorted(groups):
            sc_list = groups[meta]
            n = len(sc_list)
            n_t = max(1, round(n * test_ratio)) if n >= 3 else 0
            n_v = max(1, round(n * val_ratio)) if n >= 3 else 0
            test_scenarios.update(sc_list[:n_t])
            val_scenarios.update(sc_list[n_t : n_t + n_v])

    train: list[dict] = []
    val: list[dict] = []
    test: list[dict] = []
    for sc_key in sorted(by_scenario):
        bucket = by_scenario[sc_key]
        if sc_key in test_scenarios:
            test.extend(bucket)
        elif sc_key in val_scenarios:
            val.extend(bucket)
        else:
            train.extend(bucket)
    return train, val, test


def check_cross_split_duplicates(
    train: Sequence[dict],
    val: Sequence[dict],
    test: Sequence[dict],
    shingle_k: int = 5,
    threshold: float = 0.50,
    max_pairs_report: int = 10,
) -> dict:
    """Check scenario overlap, exact duplicates, and word-shingle near-duplicates across splits."""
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

    # Build inverted index over shingles to check near-duplicates quickly in O(N * overlap).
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

    # Compare only cross-split candidate pairs sharing >= 3 shingles (keeps memory/time tiny).
    candidate_shared: Counter[tuple[tuple[str, str], tuple[str, str]]] = Counter()
    for _sh, owners in inverted.items():
        if len(owners) > 40:
            continue  # skip ultra-common boilerplate n-grams like "how can i help you"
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
        "unique_scenarios": len({r.get("scenario_key") or r.get("scenario") for r in rows}),
        "domains": dict(sorted(Counter(r["domain"] for r in rows).items())),
        "languages": dict(sorted(Counter(r["language"] for r in rows).items())),
        "statuses": dict(sorted(Counter(r["call_status"] for r in rows).items())),
        "sentiments": dict(sorted(Counter(r["customer_sentiment"] for r in rows).items())),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split dataset by scenario and check cross-split near-duplicates.")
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
    train, val, test = split_by_scenario(
        records, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed
    )
    dup_report = check_cross_split_duplicates(train, val, test, threshold=args.near_dup_threshold)

    write_jsonl(args.out_dir / "train.jsonl", train)
    write_jsonl(args.out_dir / "val.jsonl", val)
    write_jsonl(args.out_dir / "test.jsonl", test)

    report = {
        "inputs": [str(p) for p in args.input],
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

    if dup_report["scenario_overlap_count"] > 0 or dup_report["exact_cross_split_dups"] > 0:
        print("FAIL: scenario overlap or exact duplicates found across splits!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
