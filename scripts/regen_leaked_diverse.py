#!/usr/bin/env python3
"""Regenerate every dv_* row with leaked scenario-instruction text in notes.

Uses the exact free-tier Gemini 3.1 Flash-Lite stack, grounding checks,
leak validator, per-batch save/resume, and immediate daily-quota stop.
Replaces affected rows in-place in data/generated/callscribe_diverse_4200.jsonl
while keeping clean dv_* rows, problem_keys, domains, languages, statuses,
and sentiments unchanged so problem-level splits stay identical.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import generate_data as gd  # noqa: E402
import generate_diverse_scenarios as gds  # noqa: E402

DEFAULT_SOURCE = Path("data/generated/callscribe_diverse_4200.jsonl")
DEFAULT_STAGING = Path("data/generated/callscribe_diverse_regen_staging.jsonl")
DEFAULT_MANIFEST = Path("configs/diverse_scenarios_420.json")


def find_affected_records(records: Sequence[dict]) -> list[dict]:
    return [r for r in records if gd.find_instruction_leaks(r)]


def merge_replacements(source_path: Path, staging_path: Path) -> tuple[int, int]:
    """Replace affected rows in source_path with validated rows from staging_path."""
    source_rows = gd.load_existing_records(source_path)
    staging_rows = gd.load_existing_records(staging_path)
    by_id: dict[str, dict] = {}
    for r in staging_rows:
        sid = r.get("sample_id")
        if isinstance(sid, str) and not gd.find_instruction_leaks(r):
            by_id[sid] = r

    replaced = 0
    merged: list[dict] = []
    for r in source_rows:
        sid = r.get("sample_id")
        if sid in by_id:
            merged.append(by_id[sid])
            replaced += 1
        else:
            merged.append(r)

    tmp = source_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in merged:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(source_path)

    remaining = len(find_affected_records(merged))
    return replaced, remaining


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate leaked dv_* rows on free-tier Gemini.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--staging", type=Path, default=DEFAULT_STAGING)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--min-interval-seconds", type=float, default=gd.DEFAULT_MIN_INTERVAL_SECONDS)
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args(argv)

    if args.merge_only:
        replaced, remaining = merge_replacements(args.source, args.staging)
        print(f"Merged {replaced} replacement(s) into {args.source}; {remaining} affected row(s) remaining.")
        return 0

    scenarios = gds.build_diverse_scenarios()
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(scenarios, indent=2) + "\n", encoding="utf-8")

    all_specs = gds.build_diverse_specs(scenarios, calls_per_scenario=10, batch_size=args.batch_size)
    spec_by_id = {s.sample_id: s for s in all_specs}

    source_rows = gd.load_existing_records(args.source)
    affected_rows = find_affected_records(source_rows)
    affected_ids = [r["sample_id"] for r in affected_rows]
    target_specs = [spec_by_id[sid] for sid in affected_ids if sid in spec_by_id]

    # Verify spec alignment with existing rows (fail loudly if anything drifted).
    src_by_id = {r["sample_id"]: r for r in source_rows}
    mismatches = 0
    for s in target_specs:
        r = src_by_id[s.sample_id]
        if (
            r.get("scenario_key") != s.scenario_key
            or r.get("domain") != s.domain
            or r.get("language") != s.language
            or r.get("call_status") != s.call_status
            or r.get("customer_sentiment") != s.customer_sentiment
        ):
            mismatches += 1
    if mismatches:
        print(f"ABORT: {mismatches} spec mismatch(es) vs {args.source}", file=sys.stderr)
        return gd.EXIT_ERROR

    print(
        f"Source: {args.source} ({len(source_rows)} rows) | "
        f"Affected leaked rows: {len(target_specs)} | "
        f"Staging: {args.staging}"
    )
    if args.dry_run:
        return 0

    api_key = gd.resolve_api_key()
    if not api_key:
        print("FAIL: GEMINI_API_KEY not set in env or .env.", file=sys.stderr)
        return gd.EXIT_ERROR

    rc = gd.run_generation(
        specs=target_specs,
        output_path=args.staging,
        api_key=api_key,
        batch_size=args.batch_size,
        min_interval_seconds=args.min_interval_seconds,
        max_workers=args.max_workers,
        max_calls=args.max_calls,
    )

    # Always merge whatever clean replacements were saved (even if quota stopped mid-run).
    if args.staging.exists():
        replaced, remaining = merge_replacements(args.source, args.staging)
        print(f"Merged {replaced} replacement(s) into {args.source}; {remaining} affected row(s) remaining.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
