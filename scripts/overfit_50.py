#!/usr/bin/env python3
"""Overfit a pruned google/mt5-small model on 50 clean CallScribe records.

Uses SentencePiece directly (avoiding transformers 5.x T5Tokenizer regression)
to prove the pruned model + tokenizer + 7-field output template can memorize
50 real English, Hindi, and Hinglish calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from prune_mt5_vocab import format_input_prompt, format_target_notes  # noqa: E402

PAD_ID = 0
EOS_ID = 1


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def encode_batch(sp, texts: list[str], max_length: int):
    import torch

    seqs = [sp.encode(t, out_type=int)[: max_length - 1] + [EOS_ID] for t in texts]
    max_len = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), max_len), PAD_ID, dtype=torch.long)
    attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attn_mask[i, : len(s)] = 1
    return input_ids, attn_mask


def main() -> int:
    parser = argparse.ArgumentParser(description="Overfit pruned mt5-small on 50 clean records.")
    parser.add_argument("--model-dir", type=Path, default=Path("models/pruned/mt5-small-en-hi-32k"))
    parser.add_argument("--data", type=Path, default=Path("data/samples/overfit_50.jsonl"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-input-len", type=int, default=384)
    parser.add_argument("--max-target-len", type=int, default=192)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()

    import sentencepiece as spm
    import torch
    from torch.optim import AdamW
    from transformers import MT5ForConditionalGeneration

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    records = load_jsonl(args.data)
    print(f"Loaded {len(records)} records from {args.data} | device={device}", flush=True)

    sp = spm.SentencePieceProcessor(model_file=str(args.model_dir / "spiece.model"))
    model = MT5ForConditionalGeneration.from_pretrained(args.model_dir)
    model.to(device)
    model.train()

    inputs = [format_input_prompt(r["transcript"]) for r in records]
    targets = [format_target_notes(r) for r in records]

    in_ids_all, in_mask_all = encode_batch(sp, inputs, args.max_input_len)
    tgt_ids_all, _ = encode_batch(sp, targets, args.max_target_len)
    labels_all = tgt_ids_all.clone()
    labels_all[labels_all == PAD_ID] = -100

    optimizer = AdamW(model.parameters(), lr=args.lr)
    n = len(records)
    t0 = time.time()
    loss_history: list[tuple[int, float]] = []

    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n)
        epoch_loss = 0.0
        steps = 0
        for i in range(0, n, args.batch_size):
            idx = perm[i : i + args.batch_size]
            batch_in = in_ids_all[idx].to(device)
            batch_mask = in_mask_all[idx].to(device)
            batch_lbl = labels_all[idx].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=batch_in, attention_mask=batch_mask, labels=batch_lbl)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += out.loss.item()
            steps += 1

        avg_loss = epoch_loss / steps
        loss_history.append((epoch, avg_loss))
        if epoch in (1, 5, 10, 20, 30, args.epochs) or epoch % 10 == 0:
            print(f"Epoch {epoch:3d}/{args.epochs} | loss={avg_loss:.4f} | elapsed={time.time()-t0:.1f}s", flush=True)

    # Greedy generation check on 1 EN, 1 HI, 1 Hinglish record.
    model.eval()
    sample_idxs = []
    for lang in ("english", "hindi", "hinglish"):
        for idx, r in enumerate(records):
            if r["language"] == lang:
                sample_idxs.append(idx)
                break

    required_labels = [
        "Call Summary:",
        "Customer Issue:",
        "Action Taken:",
        "Resolution:",
        "Next Steps:",
        "Customer Sentiment:",
        "Call Status:",
    ]
    exact_fields_ok = 0
    print("\n=== SAMPLE OVERFIT GENERATIONS ===")
    for idx in sample_idxs:
        in_ids = in_ids_all[idx : idx + 1].to(device)
        in_mask = in_mask_all[idx : idx + 1].to(device)
        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=in_ids,
                attention_mask=in_mask,
                max_new_tokens=args.max_target_len,
                do_sample=False,
                pad_token_id=PAD_ID,
                eos_token_id=EOS_ID,
                decoder_start_token_id=PAD_ID,
            )
        toks = [t for t in gen_ids[0].tolist() if t not in (PAD_ID, EOS_ID)]
        pred = sp.decode(toks)
        has_all = all(lbl in pred for lbl in required_labels)
        if has_all:
            exact_fields_ok += 1
        print(f"--- [{records[idx]['sample_id']} | {records[idx]['language']}] all_7_labels={has_all} ---")
        print("TARGET:\n" + targets[idx])
        print("PRED:\n" + pred)

    print(
        f"\nOverfit summary: initial_loss={loss_history[0][1]:.4f} -> final_loss={loss_history[-1][1]:.4f} "
        f"| schema_labels_ok={exact_fields_ok}/{len(sample_idxs)} | total_time={time.time()-t0:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
