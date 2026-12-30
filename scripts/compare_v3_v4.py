#!/usr/bin/env python3
"""Compare CallScribe v3 and v4 CTranslate2 int8 models side-by-side.

- Decision set: data/handwritten_test/*.jsonl (expected notes required for metrics).
- Separate regression log: data/regression_calls/regression_3.jsonl (reported
  separately and NOT counted in the v3 vs v4 decision).

Never trains or tunes on either folder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from callscribe.inference import (  # noqa: E402
    CallScribeSummarizer,
    _ID_RE,
    extract_amounts,
    extract_dates,
)

DEFAULT_HANDWRITTEN_DIR = Path("data/handwritten_test")
DEFAULT_REGRESSION_FILE = Path("data/regression_calls/regression_3.jsonl")
DEFAULT_REPORT_JSON = Path("reports/compare_v3_v4.json")


def _load_jsonl_dir(path: Path) -> list[dict]:
    if path.is_file():
        return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not path.is_dir():
        return []
    rows: list[dict] = []
    for f in sorted(path.glob("*.jsonl")):
        rows.extend(json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip())
    return rows


def evaluate_model_on_rows(
    summarizer: CallScribeSummarizer,
    rows: Sequence[dict],
    mode: str = "beam4_no_penalty",
    score_expected: bool = True,
) -> dict:
    outputs: list[dict] = []
    n = len(rows)
    st_ok = sent_ok = schema_ok = loop_n = corrupt_id_n = ungrounded_any_n = 0
    id_app = id_hit = amt_app = amt_hit = date_app = date_hit = 0
    lats: list[float] = []

    for r in rows:
        res = summarizer.summarize(r["transcript"], mode=mode)
        lats.append(res.latency_ms)
        fields = res.fields
        has_5 = len(fields) == 5
        if has_5:
            schema_ok += 1
        if res.flags.repeated_phrases or res.flags.hit_max_length:
            loop_n += 1
        if res.flags.ungrounded_ids:
            corrupt_id_n += 1
        if res.flags.has_warnings:
            ungrounded_any_n += 1

        entry: dict = {
            "sample_id": r.get("sample_id", "?"),
            "language": r.get("language", "?"),
            "latency_ms": res.latency_ms,
            "pred": res.truncated_text,
            "pred_fields": fields,
            "warnings": res.flags.messages(),
        }

        if score_expected and r.get("call_status") and r.get("customer_sentiment"):
            st_match = fields.get("Call Status", "") == r["call_status"]
            sent_match = fields.get("Customer Sentiment", "") == r["customer_sentiment"]
            if st_match:
                st_ok += 1
            if sent_match:
                sent_ok += 1
            entry["expected_status"] = r["call_status"]
            entry["status_ok"] = st_match
            entry["expected_sentiment"] = r["customer_sentiment"]
            entry["sentiment_ok"] = sent_match

            tgt_notes = " ".join(
                str(r.get(k, "")) for k in ("call_summary", "action_taken", "next_steps")
            )
            prd_notes = " ".join(
                fields.get(k, "") for k in ("Call Summary", "Action Taken", "Next Steps")
            )
            t_ids, p_ids = set(_ID_RE.findall(tgt_notes)), set(_ID_RE.findall(prd_notes))
            if t_ids:
                id_app += 1
                if t_ids == p_ids:
                    id_hit += 1
            t_amts, p_amts = extract_amounts(tgt_notes), extract_amounts(prd_notes)
            if t_amts:
                amt_app += 1
                if t_amts == p_amts:
                    amt_hit += 1
            t_dates, p_dates = extract_dates(tgt_notes), extract_dates(prd_notes)
            if t_dates:
                date_app += 1
                if t_dates == p_dates:
                    date_hit += 1

        outputs.append(entry)

    def _pct(num: int, den: int) -> float | None:
        return round(100.0 * num / den, 2) if den > 0 else None

    lats_sorted = sorted(lats)
    summary: dict = {
        "n": n,
        "schema_ok_pct": _pct(schema_ok, n),
        "loop_count": loop_n,
        "corrupted_id_calls": corrupt_id_n,
        "calls_with_any_warning": ungrounded_any_n,
        "latency_p50_ms": round(lats_sorted[len(lats_sorted) // 2], 1) if lats_sorted else None,
        "latency_mean_ms": round(sum(lats) / len(lats), 1) if lats else None,
    }
    if score_expected and any(r.get("call_status") for r in rows):
        summary.update(
            {
                "status_acc_pct": _pct(st_ok, n),
                "sentiment_acc_pct": _pct(sent_ok, n),
                "id_exact_pct": _pct(id_hit, id_app),
                "id_applicable_n": id_app,
                "amt_exact_pct": _pct(amt_hit, amt_app),
                "amt_applicable_n": amt_app,
                "date_exact_pct": _pct(date_hit, date_app),
                "date_applicable_n": date_app,
            }
        )
    return {"summary": summary, "outputs": outputs}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare v3 vs v4 on handwritten_test (plus separate regression_calls).")
    parser.add_argument("--v3-dir", type=Path, required=True)
    parser.add_argument("--v4-dir", type=Path, required=True)
    parser.add_argument("--handwritten-dir", type=Path, default=DEFAULT_HANDWRITTEN_DIR)
    parser.add_argument("--regression-file", type=Path, default=DEFAULT_REGRESSION_FILE)
    parser.add_argument("--mode", choices=("beam4_no_penalty", "greedy"), default="beam4_no_penalty")
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    args = parser.parse_args(argv)

    v3 = CallScribeSummarizer(args.v3_dir)
    v4 = CallScribeSummarizer(args.v4_dir)

    hw_rows = _load_jsonl_dir(args.handwritten_dir)
    reg_rows = _load_jsonl_dir(args.regression_file)

    report: dict = {
        "v3_dir": str(args.v3_dir),
        "v4_dir": str(args.v4_dir),
        "mode": args.mode,
        "handwritten_decision_set": None,
        "regression_calls_separate_not_counted": None,
    }

    if hw_rows:
        print(f"=== DECISION SET: {args.handwritten_dir} ({len(hw_rows)} calls) ===")
        v3_hw = evaluate_model_on_rows(v3, hw_rows, mode=args.mode, score_expected=True)
        v4_hw = evaluate_model_on_rows(v4, hw_rows, mode=args.mode, score_expected=True)
        report["handwritten_decision_set"] = {"v3": v3_hw, "v4": v4_hw}
        print("v3:", json.dumps(v3_hw["summary"]))
        print("v4:", json.dumps(v4_hw["summary"]))
    else:
        print(f"No .jsonl calls found in {args.handwritten_dir} yet — decision set skipped.")

    if reg_rows:
        print(f"\n=== SEPARATE REGRESSION LOG (NOT COUNTED IN DECISION): {args.regression_file} ({len(reg_rows)} calls) ===")
        v3_reg = evaluate_model_on_rows(v3, reg_rows, mode=args.mode, score_expected=False)
        v4_reg = evaluate_model_on_rows(v4, reg_rows, mode=args.mode, score_expected=False)
        report["regression_calls_separate_not_counted"] = {"v3": v3_reg, "v4": v4_reg}
        print("v3:", json.dumps(v3_reg["summary"]))
        print("v4:", json.dumps(v4_reg["summary"]))

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved comparison report to {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
