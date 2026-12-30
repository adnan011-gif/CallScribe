#!/usr/bin/env python3
"""Evaluate CTranslate2 int8 CallScribe model on CPU across the validation split.

Uses ONLY ctranslate2 + sentencepiece (exact offline Streamlit runtime stack —
zero torch, zero transformers, zero network calls).

Compares decoding configs (greedy vs beam size 4 with repetition_penalty and
no_repeat_ngram_size), reports per-language accuracy, exact entity match
(IDs, amounts, dates), repetition-loop rate, and latency, and saves 10 outputs
from 10 distinct validation problems with their targets.

NEVER touches data/splits/test.jsonl.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import time
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from callscribe.schema import OUTPUT_FIELDS  # noqa: E402
from generate_data import _extract_amounts, _extract_normalized_dates, _ID_RE  # noqa: E402
from prune_mt5_vocab import format_input_prompt, format_target_notes  # noqa: E402
from split_dataset import problem_key_for_record  # noqa: E402

EOS_TOKEN = "</s>"
DEFAULT_MODEL_DIR = Path("models/final")
DEFAULT_VAL_PATH = Path("data/splits/val.jsonl")
DEFAULT_REPORT_JSON = Path("reports/eval_ct2_v2_val.json")
DEFAULT_SAMPLES_TXT = Path("reports/eval_ct2_v2_samples10.txt")

FIELD_PATTERNS = {
    field: (
        re.escape(field)
        + r":\s*(.*?)"
        + (
            r"(?=\s+" + re.escape(OUTPUT_FIELDS[i + 1]) + r":|\s*$)"
            if i + 1 < len(OUTPUT_FIELDS)
            else r"$"
        )
    )
    for i, field in enumerate(OUTPUT_FIELDS)
}


def parse_fields(text: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for field, pat in FIELD_PATTERNS.items():
        m = re.search(pat, text, re.S)
        if m:
            parsed[field] = m.group(1).strip()
    return parsed


def truncate_after_status(text: str) -> str:
    """Stop output immediately after the Call Status value."""
    m = re.search(r"(Call Status:\s*(?:Resolved|Pending|Escalated))", text)
    if m:
        return text[: m.end()].strip()
    return text.strip()


def has_within_field_loop(parsed: dict[str, str], hit_max_len: bool = False) -> bool:
    """Detect repetition loops inside a single field (ignore legitimate cross-field reuse)."""
    if hit_max_len:
        return True
    for val in parsed.values():
        words = val.lower().split()
        if len(words) >= 12:
            ngrams4 = Counter(tuple(words[i : i + 4]) for i in range(len(words) - 3))
            if ngrams4 and ngrams4.most_common(1)[0][1] >= 3:
                return True
        if len(words) >= 16:
            ngrams6 = Counter(tuple(words[i : i + 6]) for i in range(len(words) - 5))
            if ngrams6 and ngrams6.most_common(1)[0][1] >= 2:
                return True
    return False


def has_repetition_loop(text: str, hit_max_len: bool = False) -> bool:
    """Legacy whole-text check kept for comparison."""
    if hit_max_len:
        return True
    words = text.lower().split()
    if len(words) >= 12:
        ngrams4 = Counter(tuple(words[i : i + 4]) for i in range(len(words) - 3))
        if ngrams4 and ngrams4.most_common(1)[0][1] >= 3:
            return True
    if len(words) >= 16:
        ngrams6 = Counter(tuple(words[i : i + 6]) for i in range(len(words) - 5))
        if ngrams6 and ngrams6.most_common(1)[0][1] >= 2:
            return True
    return False


def _notes_from_record(rec: dict) -> str:
    return " ".join(
        str(rec.get(k, ""))
        for k in ("call_summary", "action_taken", "next_steps")
    )


def _notes_from_parsed(parsed: dict[str, str]) -> str:
    return " ".join(
        parsed.get(k, "")
        for k in ("Call Summary", "Action Taken", "Next Steps")
    )


def _entity_match(target_set: set, pred_set: set) -> bool:
    return target_set == pred_set


def encode_tokens(sp, text: str, max_input_len: int = 512) -> list[str]:
    pieces = sp.encode(format_input_prompt(text), out_type=str)
    if len(pieces) > max_input_len - 1:
        pieces = pieces[: max_input_len - 1]
    return pieces + [EOS_TOKEN]


def evaluate_config(
    translator,
    sp,
    rows: Sequence[dict],
    cfg: dict,
    max_input_len: int = 512,
    max_decoding_length: int = 192,
    batch_size: int = 16,
    latency_probe_per_lang: int = 10,
) -> tuple[dict, list[dict]]:
    name = cfg["name"]
    beam_size = cfg["beam_size"]
    rep_pen = cfg["repetition_penalty"]
    no_rep = cfg["no_repeat_ngram_size"]

    tokenized = [encode_tokens(sp, r["transcript"], max_input_len=max_input_len) for r in rows]

    t0 = time.perf_counter()
    results = translator.translate_batch(
        tokenized,
        beam_size=beam_size,
        repetition_penalty=rep_pen,
        no_repeat_ngram_size=no_rep,
        max_decoding_length=max_decoding_length,
        max_batch_size=batch_size,
        batch_type="examples",
        disable_unk=True,
    )
    total_wall_s = time.perf_counter() - t0
    batch_ms_per_call = 1000.0 * total_wall_s / max(1, len(rows))

    # Real single-call (batch_size=1) latency probe per language.
    lat_by_lang: dict[str, list[float]] = defaultdict(list)
    for lang in ("english", "hindi", "hinglish"):
        idxs = [i for i, r in enumerate(rows) if r["language"] == lang][:latency_probe_per_lang]
        for i in idxs:
            ts = time.perf_counter()
            translator.translate_batch(
                [tokenized[i]],
                beam_size=beam_size,
                repetition_penalty=rep_pen,
                no_repeat_ngram_size=no_rep,
                max_decoding_length=max_decoding_length,
                disable_unk=True,
            )
            lat_by_lang[lang].append((time.perf_counter() - ts) * 1000.0)

    def _agg_bucket() -> dict[str, int]:
        return {
            "n": 0,
            "schema_ok": 0,
            "status_ok": 0,
            "sent_ok": 0,
            "id_applicable": 0,
            "id_exact": 0,
            "id_all_exact": 0,
            "id_corrupted": 0,
            "amt_applicable": 0,
            "amt_exact": 0,
            "amt_all_exact": 0,
            "date_applicable": 0,
            "date_exact": 0,
            "date_all_exact": 0,
            "rep_loops": 0,
            "old_rep_loops": 0,
            "hit_max_len": 0,
        }

    buckets: dict[str, dict[str, int]] = {
        "overall": _agg_bucket(),
        "english": _agg_bucket(),
        "hindi": _agg_bucket(),
        "hinglish": _agg_bucket(),
    }
    detailed: list[dict] = []

    for r, res in zip(rows, results):
        hyp_pieces = res.hypotheses[0]
        raw_text = sp.decode(hyp_pieces)
        pred_text = truncate_after_status(raw_text)
        # Only count max-length hit if Call Status wasn't completed cleanly.
        completed_status = bool(re.search(r"Call Status:\s*(?:Resolved|Pending|Escalated)\b", raw_text))
        hit_max = (len(hyp_pieces) >= max_decoding_length) and (not completed_status)
        parsed = parse_fields(pred_text)

        schema_ok = len(parsed) == len(OUTPUT_FIELDS)
        st_ok = parsed.get("Call Status", "") == r["call_status"]
        sent_ok = parsed.get("Customer Sentiment", "") == r["customer_sentiment"]
        loop = has_within_field_loop(parsed, hit_max_len=hit_max)
        old_loop = has_repetition_loop(pred_text, hit_max_len=(len(hyp_pieces) >= max_decoding_length))

        tx_ids = set(_ID_RE.findall(r.get("transcript", "")))
        tgt_notes = _notes_from_record(r)
        prd_notes = _notes_from_parsed(parsed)
        tgt_ids = set(_ID_RE.findall(tgt_notes))
        prd_ids = set(_ID_RE.findall(prd_notes))
        # Corrupted/invented ID = any ID emitted in notes that does NOT exist verbatim in transcript.
        corrupted_ids = prd_ids - tx_ids
        tgt_amts = _extract_amounts(tgt_notes)
        prd_amts = _extract_amounts(prd_notes)
        tgt_dates = _extract_normalized_dates(tgt_notes)
        prd_dates = _extract_normalized_dates(prd_notes)

        for key in ("overall", r["language"]):
            b = buckets[key]
            b["n"] += 1
            if schema_ok: b["schema_ok"] += 1
            if st_ok: b["status_ok"] += 1
            if sent_ok: b["sent_ok"] += 1
            if loop: b["rep_loops"] += 1
            if old_loop: b["old_rep_loops"] += 1
            if hit_max: b["hit_max_len"] += 1
            if corrupted_ids: b["id_corrupted"] += 1

            if tgt_ids:
                b["id_applicable"] += 1
                if _entity_match(tgt_ids, prd_ids):
                    b["id_exact"] += 1
            if _entity_match(tgt_ids, prd_ids):
                b["id_all_exact"] += 1

            if tgt_amts:
                b["amt_applicable"] += 1
                if _entity_match(tgt_amts, prd_amts):
                    b["amt_exact"] += 1
            if _entity_match(tgt_amts, prd_amts):
                b["amt_all_exact"] += 1

            if tgt_dates:
                b["date_applicable"] += 1
                if _entity_match(tgt_dates, prd_dates):
                    b["date_exact"] += 1
            if _entity_match(tgt_dates, prd_dates):
                b["date_all_exact"] += 1

        detailed.append(
            {
                "sample_id": r["sample_id"],
                "problem_key": problem_key_for_record(r),
                "language": r["language"],
                "domain": r["domain"],
                "call_status": r["call_status"],
                "customer_sentiment": r["customer_sentiment"],
                "target": format_target_notes(r).replace("\n", " | "),
                "pred": pred_text,
                "status_ok": st_ok,
                "sent_ok": sent_ok,
                "rep_loop": loop,
            }
        )

    def _pct(num: int, den: int) -> float:
        return round(100.0 * num / max(1, den), 2)

    all_lats = sorted(x for vals in lat_by_lang.values() for x in vals)
    metrics: dict[str, dict] = {}
    for key, b in buckets.items():
        lats = sorted(lat_by_lang[key]) if key in lat_by_lang else all_lats
        mean_lat = round(sum(lats) / max(1, len(lats)), 1) if lats else 0.0
        p50_lat = round(lats[len(lats) // 2], 1) if lats else 0.0
        p95_lat = round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 1) if lats else 0.0
        metrics[key] = {
            "n": b["n"],
            "schema_ok_pct": _pct(b["schema_ok"], b["n"]),
            "status_acc_pct": _pct(b["status_ok"], b["n"]),
            "sentiment_acc_pct": _pct(b["sent_ok"], b["n"]),
            "id_exact_when_present_pct": _pct(b["id_exact"], b["id_applicable"]),
            "id_applicable_n": b["id_applicable"],
            "id_corrupted_n": b["id_corrupted"],
            "id_corrupted_pct": _pct(b["id_corrupted"], b["n"]),
            "amt_exact_when_present_pct": _pct(b["amt_exact"], b["amt_applicable"]),
            "amt_applicable_n": b["amt_applicable"],
            "date_exact_when_present_pct": _pct(b["date_exact"], b["date_applicable"]),
            "date_applicable_n": b["date_applicable"],
            "rep_loop_rate_pct": _pct(b["rep_loops"], b["n"]),
            "rep_loop_within_field_n": b["rep_loops"],
            "old_rep_loop_rate_pct": _pct(b["old_rep_loops"], b["n"]),
            "hit_max_len_n": b["hit_max_len"],
            "single_call_latency_ms": {"mean": mean_lat, "p50": p50_lat, "p95": p95_lat, "probe_n": len(lats)},
        }

    summary = {
        "config": cfg,
        "total_wall_s": round(total_wall_s, 2),
        "batch_ms_per_call": round(batch_ms_per_call, 1),
        "metrics": metrics,
    }
    print(
        f"[{name}] wall={total_wall_s:.1f}s ({batch_ms_per_call:.1f} ms/call batch) | "
        f"status={metrics['overall']['status_acc_pct']}% | sent={metrics['overall']['sentiment_acc_pct']}% | "
        f"ID={metrics['overall']['id_exact_when_present_pct']}% (corrupted={metrics['overall']['id_corrupted_n']}) | "
        f"amt={metrics['overall']['amt_exact_when_present_pct']}% | date={metrics['overall']['date_exact_when_present_pct']}% | "
        f"loop_wf={metrics['overall']['rep_loop_rate_pct']}% (old={metrics['overall']['old_rep_loop_rate_pct']}%, max={metrics['overall']['hit_max_len_n']}) | "
        f"lat_p50={metrics['overall']['single_call_latency_ms']['p50']}ms",
        flush=True,
    )
    return summary, detailed


def pick_10_diverse_problems(detailed: Sequence[dict]) -> list[dict]:
    chosen: list[dict] = []
    seen_problems: set[str] = set()
    # Balance across languages: 3 EN, 3 HI, 4 Hinglish
    quotas = [("english", 3), ("hindi", 3), ("hinglish", 4)]
    for lang, q in quotas:
        count = 0
        for d in detailed:
            if d["language"] == lang and d["problem_key"] not in seen_problems:
                chosen.append(d)
                seen_problems.add(d["problem_key"])
                count += 1
                if count >= q:
                    break
    return chosen


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate CTranslate2 int8 model on CPU (val split only).")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--val-path", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument("--max-input-len", type=int, default=512)
    parser.add_argument("--max-decoding-length", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--samples-txt", type=Path, default=DEFAULT_SAMPLES_TXT)
    parser.add_argument(
        "--configs",
        type=str,
        default="greedy,beam4_no_penalty",
        help="Comma-separated decoding config names: greedy, beam4_no_penalty, beam4_rp1.05",
    )
    args = parser.parse_args(argv)

    import ctranslate2
    import sentencepiece as spm

    if "test.jsonl" in str(args.val_path):
        print("ABORT: refusing to tune/evaluate on test.jsonl!", file=sys.stderr)
        return 1

    rows = [json.loads(l) for l in args.val_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(rows)} validation records from {args.val_path}", flush=True)

    sp = spm.SentencePieceProcessor(model_file=str(args.model_dir / "spiece.model"))
    translator = ctranslate2.Translator(
        str(args.model_dir), device="cpu", compute_type="int8", intra_threads=0
    )

    available_configs = {
        "greedy": {"name": "greedy", "beam_size": 1, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0},
        "beam4_no_penalty": {"name": "beam4_no_penalty", "beam_size": 4, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0},
        "beam4_rp1.05": {"name": "beam4_rp1.05", "beam_size": 4, "repetition_penalty": 1.05, "no_repeat_ngram_size": 0},
    }
    wanted = [c.strip() for c in args.configs.split(",") if c.strip()]
    configs = [available_configs[w] for w in wanted]

    all_summaries: list[dict] = []
    best_detailed: list[dict] = []
    best_key: tuple[float, float] = (-1.0, -1.0)
    best_name = ""

    for cfg in configs:
        summary, detailed = evaluate_config(
            translator=translator,
            sp=sp,
            rows=rows,
            cfg=cfg,
            max_input_len=args.max_input_len,
            max_decoding_length=args.max_decoding_length,
            batch_size=args.batch_size,
        )
        all_summaries.append(summary)
        ov = summary["metrics"]["overall"]
        score = (
            ov["status_acc_pct"] + ov["sentiment_acc_pct"] + ov["id_exact_when_present_pct"] - ov["rep_loop_rate_pct"],
            -ov["single_call_latency_ms"]["p50"],
        )
        if score > best_key:
            best_key = score
            best_name = cfg["name"]
            best_detailed = detailed

    report = {
        "model_dir": str(args.model_dir),
        "val_path": str(args.val_path),
        "val_count": len(rows),
        "best_config": best_name,
        "configs": all_summaries,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Save 10 outputs from 10 different validation problems using best config.
    samples10 = pick_10_diverse_problems(best_detailed)
    lines = [f"Best config: {best_name} | 10 outputs from 10 distinct validation problems\n"]
    for i, s in enumerate(samples10, 1):
        lines.append("=" * 72)
        lines.append(
            f"#{i:02d} [{s['sample_id']} | {s['problem_key']} | {s['domain']} | {s['language']} | "
            f"status={s['call_status']} (ok={s['status_ok']}) | sent={s['customer_sentiment']} (ok={s['sent_ok']}) | loop={s['rep_loop']}]"
        )
        lines.append(f"TARGET: {s['target']}")
        lines.append(f"PRED:   {s['pred']}")
    args.samples_txt.parent.mkdir(parents=True, exist_ok=True)
    args.samples_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\nSaved report to {args.report_json} and 10 problem samples to {args.samples_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
