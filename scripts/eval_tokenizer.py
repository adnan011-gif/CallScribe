#!/usr/bin/env python3
"""Compare original google/mt5-small vs pruned SentencePiece tokenizer on UNSEEN text.

Tests English, Hindi (Devanagari), Hinglish, names, numbers, ₹ amounts, and
held-out topics NOT used in vocab selection (gas, electricity, train refunds).
Reports <unk> rate, byte-fallback rate, and average tokens per word.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

# Strictly UNSEEN evaluation sentences (never passed to vocabulary selection!).
UNSEEN_EVAL_SETS: dict[str, list[str]] = {
    "english": [
        "Customer Rahul Deshmukh called about his PNG gas pipeline bill of ₹1,845.50 for April.",
        "The electricity meter reading in Pune showed 412 units instead of 180 units after replacement.",
        "I cancelled train ticket PNR 4512890347 for Rajdhani Express and still await a ₹2,360 refund.",
        "My domestic LPG cylinder booking #884120 has been delayed for five days in Jaipur.",
        "Smart meter recharge of ₹750 failed twice on electricity connection CA-90341827.",
    ],
    "hindi": [
        "ग्राहक राकेश शर्मा का घरेलू गैस सिलेंडर बुकिंग नंबर 774219 अभी तक डिलीवर नहीं हुआ।",
        "पिछले महीने बिजली का बिल ₹3,420.75 आया है, जबकि मीटर रीडिंग सिर्फ़ 210 यूनिट थी।",
        "मैंने रेलवे टिकट पीएनआर 6192837450 रद्द किया था, पर ₹1,185 का रिफंड अभी तक खाते में नहीं आया।",
        "इंदौर में गैस पाइपलाइन लीकेज की शिकायत दर्ज की गई और इमरजेंसी टीम को सूचना दी गई।",
        "नया बिजली कनेक्शन लगाने के लिए ₹2,500 जमा किए गए हैं, लेकिन तकनीशियन अभी नहीं आए।",
    ],
    "hinglish": [
        "Sir, mera LPG gas cylinder ₹910 ka book kiya tha 14 June ko, par delivery abhi tak nahi hui.",
        "Bijli ka bill ₹4,680 aa gaya hai, meter fast chal raha hai, Amit Kulkarni ne complaint ki.",
        "Maine IRCTC train ticket PNR 8234190562 cancel kar diya tha, ₹1,490 refund pending hai.",
        "Gas agency wale phone nahi utha rahe, please jaldi check karke update de dijiye.",
        "Electricity outage subah 8 baje se hai Sector 18 mein, kab tak light wapas aayegi?",
    ],
    "names_numbers_rupee": [
        "Priyanka Nair, Mohammed Irfan, Harpreet Kaur, Venkat Subramanian, Debashish Roy.",
        "Amounts: ₹99, ₹499.00, ₹12,500, ₹1,04,999.50, ₹250000.",
        "IDs & refs: PNR-4829104812, GAS-77219, ELEC-900418, CA-1100223344, 011-23456789.",
    ],
}


def evaluate_sp(sp, texts: Sequence[str]) -> dict:
    total_tokens = 0
    total_words = 0
    unk_tokens = 0
    byte_tokens = 0
    unk_id = sp.unk_id()

    for text in texts:
        ids = sp.encode(text, out_type=int)
        total_tokens += len(ids)
        total_words += max(1, len(text.split()))
        for tid in ids:
            if tid == unk_id:
                unk_tokens += 1
            piece = sp.id_to_piece(tid)
            if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
                byte_tokens += 1

    return {
        "words": total_words,
        "tokens": total_tokens,
        "tokens_per_word": round(total_tokens / max(1, total_words), 3),
        "unk_tokens": unk_tokens,
        "unk_rate_pct": round(100.0 * unk_tokens / max(1, total_tokens), 4),
        "byte_tokens": byte_tokens,
        "byte_fallback_pct": round(100.0 * byte_tokens / max(1, total_tokens), 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate pruned vs original mT5 SentencePiece tokenizer.")
    parser.add_argument("--pruned-spiece", type=Path, default=Path("models/pruned/mt5-small-en-hi-32k/spiece.model"))
    parser.add_argument("--base-model", default="google/mt5-small")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    from huggingface_hub import hf_hub_download
    import sentencepiece as spm

    orig_sp_path = Path(hf_hub_download(repo_id=args.base_model, filename="spiece.model"))
    orig_sp = spm.SentencePieceProcessor(model_file=str(orig_sp_path))
    pruned_sp = spm.SentencePieceProcessor(model_file=str(args.pruned_spiece))

    results: dict[str, dict] = {
        "orig_vocab_size": orig_sp.get_piece_size(),
        "pruned_vocab_size": pruned_sp.get_piece_size(),
        "subsets": {},
    }

    print(f"{'Subset':22s} | {'Orig tok/w':>10s} | {'Pruned tok/w':>12s} | {'Orig unk%':>9s} | {'Pruned unk%':>11s} | {'Orig byte%':>10s} | {'Pruned byte%':>12s}")
    print("-" * 102)
    for name, texts in UNSEEN_EVAL_SETS.items():
        r_orig = evaluate_sp(orig_sp, texts)
        r_prun = evaluate_sp(pruned_sp, texts)
        results["subsets"][name] = {"orig": r_orig, "pruned": r_prun}
        print(
            f"{name:22s} | {r_orig['tokens_per_word']:10.3f} | {r_prun['tokens_per_word']:12.3f} "
            f"| {r_orig['unk_rate_pct']:8.4f}% | {r_prun['unk_rate_pct']:10.4f}% "
            f"| {r_orig['byte_fallback_pct']:9.3f}% | {r_prun['byte_fallback_pct']:11.3f}%"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
