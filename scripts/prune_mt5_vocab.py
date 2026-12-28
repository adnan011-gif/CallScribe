#!/usr/bin/env python3
"""Prune google/mt5-small vocabulary for CallScribe (English, Hindi/Devanagari, Hinglish).

Shrinks the 250,112-token mT5 vocabulary to ~32,000 tokens (configurable) while keeping:
  1. Special tokens (<pad>=0, </s>=1, <unk>=2) and byte-fallback tokens (<0x00>..<0xFF>).
  2. Every token appearing in the supplied CallScribe JSONL corpus & 7-field output template.
  3. High-frequency ASCII/Latin/punctuation/digit and Devanagari tokens from the original
     SentencePiece vocab up to --target-vocab-size.

At 32,000 tokens, google/mt5-small shrinks from ~300M params to ~77M params, keeping the
final CTranslate2 int8 model folder (~78-82 MB) safely under the 100,000,000-byte limit.

Note: outputs go to models/pruned/ by default (gitignored; never commit unquantized weights).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from callscribe.schema import (  # noqa: E402
    CALL_STATUS_VALUES,
    DEFAULT_NEXT_STEPS,
    DEFAULT_RESOLUTION,
    OUTPUT_FIELDS,
    SENTIMENT_VALUES,
)

DEFAULT_BASE_MODEL = "google/mt5-small"
DEFAULT_OUTPUT_DIR = Path("models/pruned/mt5-small-en-hi-32k")
DEFAULT_TARGET_VOCAB_SIZE = 32_000
DEFAULT_CORPUS = Path("data/generated/callscribe_5000.jsonl")

_LATIN_ALLOWED_RE = re.compile(r"^[\u2581\x20-\x7e\u2013\u2014\u2018\u2019\u201c\u201d\u20b9\u00a0]+$")
_HAS_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_HAS_LATIN_RE = re.compile(r"[A-Za-z0-9]")


def is_english_or_hindi_piece(piece: str) -> bool:
    """Return True if a SentencePiece token is relevant to English, Hindi, or Hinglish."""
    if not piece:
        return False
    # Byte fallback tokens (<0x00>..<0xFF>) ensure zero unknown chars.
    if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
        return True
    # Pure ASCII/Latin/punctuation/digits/INR sign.
    if _LATIN_ALLOWED_RE.match(piece):
        return True
    # Devanagari (possibly combined with sentencepiece '▁' or ASCII digits/punct).
    if _HAS_DEVANAGARI_RE.search(piece):
        cleaned = piece.replace("\u2581", "").replace(" ", "")
        # Reject mixed CJK/Cyrillic/Arabic junk glued to Devanagari.
        return all(
            ("\u0900" <= ch <= "\u097f")
            or ch.isdigit()
            or ch in ".,?!:;/-()'\"₹"
            for ch in cleaned
        )
    return False


def select_kept_token_ids(
    pieces: Sequence[str],
    piece_types: Sequence[int] | None = None,
    corpus_token_ids: Iterable[int] = (),
    target_vocab_size: int = DEFAULT_TARGET_VOCAB_SIZE,
    keep_extra_ids: int = 16,
) -> list[int]:
    """Select sorted original token IDs to keep, preserving <pad>=0, </s>=1, <unk>=2.

    ``piece_types`` matches SentencePiece ModelProto.SentencePiece.Type values
    (2=UNKNOWN, 3=CONTROL, 6=BYTE).
    """
    vocab_size = len(pieces)
    if target_vocab_size < 1024 or target_vocab_size > vocab_size:
        raise ValueError(
            f"target_vocab_size must be in [1024, {vocab_size}], got {target_vocab_size}"
        )

    kept: set[int] = set()
    # 1. Core special tokens (always kept at original indices 0, 1, 2).
    for special_id in (0, 1, 2):
        if special_id < vocab_size:
            kept.add(special_id)

    # 2. Byte-fallback tokens (<0x00>..<0xFF>) and small subset of <extra_id_*> sentinels.
    extra_kept = 0
    for idx, piece in enumerate(pieces):
        ptype = piece_types[idx] if piece_types is not None else 1
        if ptype in (2, 3, 6) and not piece.startswith("<extra_id_"):
            kept.add(idx)
        elif piece.startswith("<extra_id_") and extra_kept < keep_extra_ids:
            kept.add(idx)
            extra_kept += 1
        elif len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
            kept.add(idx)

    # 3. Every token observed in the CallScribe training corpus & output schema.
    for tid in corpus_token_ids:
        if 0 <= tid < vocab_size and len(kept) < target_vocab_size:
            kept.add(tid)

    # 4. Priority-ordered English/ASCII/Latin & Devanagari tokens from original vocab.
    # Prioritize Devanagari proportionally so Hindi gets strong coverage alongside English/Hinglish.
    hi_candidates: list[int] = []
    lat_candidates: list[int] = []
    for idx, piece in enumerate(pieces):
        if idx in kept or piece.startswith("<extra_id_"):
            continue
        if not is_english_or_hindi_piece(piece):
            continue
        if _HAS_DEVANAGARI_RE.search(piece):
            hi_candidates.append(idx)
        elif _HAS_LATIN_RE.search(piece) or "\u2581" in piece or piece in ".,?!:;/-()'\"₹":
            lat_candidates.append(idx)

    # Round-robin balance: keep ~60% Latin/ASCII and ~40% Devanagari for remaining budget.
    remaining = target_vocab_size - len(kept)
    if remaining > 0:
        hi_quota = min(len(hi_candidates), int(remaining * 0.40))
        lat_quota = min(len(lat_candidates), remaining - hi_quota)
        for tid in hi_candidates[:hi_quota]:
            kept.add(tid)
        for tid in lat_candidates[:lat_quota]:
            kept.add(tid)

        # Backfill any leftover slots from either pool in original index order.
        if len(kept) < target_vocab_size:
            for tid in lat_candidates[lat_quota:] + hi_candidates[hi_quota:]:
                if len(kept) >= target_vocab_size:
                    break
                kept.add(tid)

    return sorted(kept)


def format_target_notes(record: dict) -> str:
    return "\n".join(
        [
            f"Call Summary: {record['call_summary'].strip()}",
            f"Customer Issue: {record['customer_issue'].strip()}",
            f"Action Taken: {record['action_taken'].strip()}",
            f"Resolution: {record['resolution'].strip()}",
            f"Next Steps: {record['next_steps'].strip()}",
            f"Customer Sentiment: {record['customer_sentiment']}",
            f"Call Status: {record['call_status']}",
        ]
    )


def format_input_prompt(transcript: str) -> str:
    return f"summarize call transcript: {transcript.strip()}"


def collect_corpus_texts(corpus_paths: Sequence[Path]) -> list[str]:
    texts = [
        "summarize call transcript:",
        "\n".join(f"{f}:" for f in OUTPUT_FIELDS),
        " ".join(SENTIMENT_VALUES),
        " ".join(CALL_STATUS_VALUES),
        DEFAULT_RESOLUTION,
        DEFAULT_NEXT_STEPS,
    ]
    for path in corpus_paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            texts.append(format_input_prompt(rec["transcript"]))
            texts.append(format_target_notes(rec))
    return texts


def prune_sentencepiece_proto(src_model_path: Path, dst_model_path: Path, keep_ids: Sequence[int]) -> None:
    """Write a new SentencePiece .model file keeping only ``keep_ids`` in order."""
    from sentencepiece import sentencepiece_model_pb2 as sp_pb2

    proto = sp_pb2.ModelProto()
    proto.ParseFromString(src_model_path.read_bytes())

    new_pieces = [proto.pieces[i] for i in keep_ids]
    del proto.pieces[:]
    proto.pieces.extend(new_pieces)

    dst_model_path.parent.mkdir(parents=True, exist_ok=True)
    dst_model_path.write_bytes(proto.SerializeToString())


def prune_mt5_model(
    base_model: str = DEFAULT_BASE_MODEL,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    corpus_paths: Sequence[Path] = (DEFAULT_CORPUS,),
    target_vocab_size: int = DEFAULT_TARGET_VOCAB_SIZE,
) -> dict:
    from huggingface_hub import hf_hub_download
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2 as sp_pb2
    import torch
    from transformers import MT5ForConditionalGeneration

    print(f"Loading SentencePiece model from {base_model}...")
    src_sp_path = Path(hf_hub_download(repo_id=base_model, filename="spiece.model"))
    proto = sp_pb2.ModelProto()
    proto.ParseFromString(src_sp_path.read_bytes())
    pieces = [p.piece for p in proto.pieces]
    piece_types = [p.type for p in proto.pieces]
    orig_vocab = len(pieces)
    print(f"Original SentencePiece vocab size: {orig_vocab:,}")

    # Collect token IDs actually used in CallScribe corpus using SentencePiece directly.
    orig_sp = spm.SentencePieceProcessor(model_file=str(src_sp_path))
    corpus_ids: set[int] = set()
    corpus_texts = collect_corpus_texts(corpus_paths)
    print(f"Scanning {len(corpus_texts)} corpus text(s) for required tokens...")
    for text in corpus_texts:
        corpus_ids.update(orig_sp.encode(text, out_type=int))
    print(f"Unique tokens observed in corpus + schema: {len(corpus_ids):,}")

    keep_ids = select_kept_token_ids(
        pieces=pieces,
        piece_types=piece_types,
        corpus_token_ids=corpus_ids,
        target_vocab_size=target_vocab_size,
    )
    new_vocab = len(keep_ids)
    # Sanity: <pad>=0, </s>=1, <unk>=2 must stay in exact positions.
    assert keep_ids[:3] == [0, 1, 2], f"Core special token IDs shifted: {keep_ids[:5]}"
    print(f"Selected kept vocab size: {new_vocab:,} ({100.0 * new_vocab / orig_vocab:.1f}% of original)")

    # Write pruned spiece.model.
    output_dir.mkdir(parents=True, exist_ok=True)
    dst_sp_path = output_dir / "spiece.model"
    prune_sentencepiece_proto(src_sp_path, dst_sp_path, keep_ids)

    # Slice model embeddings + lm_head (mT5 does NOT tie embeddings and lm_head!).
    print(f"Loading base model {base_model} on CPU...")
    model = MT5ForConditionalGeneration.from_pretrained(base_model, dtype=torch.float32)
    orig_params = sum(p.numel() for p in model.parameters())
    keep_tensor = torch.tensor(keep_ids, dtype=torch.long)

    def _slice_emb(emb_layer: torch.nn.Embedding) -> torch.nn.Embedding:
        new_emb = torch.nn.Embedding(new_vocab, emb_layer.embedding_dim, padding_idx=emb_layer.padding_idx)
        with torch.no_grad():
            new_emb.weight.copy_(emb_layer.weight.index_select(0, keep_tensor))
        return new_emb

    with torch.no_grad():
        old_shared_w = model.shared.weight.index_select(0, keep_tensor).clone()
        model.shared = _slice_emb(model.shared)
        model.encoder.embed_tokens = model.shared if model.config.tie_word_embeddings else _slice_emb(model.encoder.embed_tokens)
        model.decoder.embed_tokens = model.shared if model.config.tie_word_embeddings else _slice_emb(model.decoder.embed_tokens)

        # In mT5, tie_word_embeddings is False so lm_head is independent.
        old_lm_head = model.lm_head
        new_lm_head = torch.nn.Linear(old_lm_head.in_features, new_vocab, bias=old_lm_head.bias is not None)
        new_lm_head.weight.copy_(old_lm_head.weight.index_select(0, keep_tensor))
        if old_lm_head.bias is not None and new_lm_head.bias is not None:
            new_lm_head.bias.copy_(old_lm_head.bias.index_select(0, keep_tensor))
        model.lm_head = new_lm_head
        assert torch.allclose(model.shared.weight, old_shared_w)

    model.config.vocab_size = new_vocab
    # mT5 uses untied shared/embed_tokens and lm_head weights.
    model.config.tie_word_embeddings = False
    # Clear eos/pad/unk sanity against original indices.
    model.config.pad_token_id = 0
    model.config.eos_token_id = 1
    model.config.decoder_start_token_id = 0

    new_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {orig_params:,} -> {new_params:,} ({100.0 * new_params / orig_params:.1f}%)")
    print(f"Estimated CTranslate2 int8 weight size: ~{new_params / 1_000_000:.1f} MB (target < 100 MB)")

    model.save_pretrained(output_dir, safe_serialization=True)
    # Verify round-trip tokenization on EN, HI, and Hinglish samples with SentencePiece directly.
    pruned_sp = spm.SentencePieceProcessor(model_file=str(dst_sp_path))
    assert pruned_sp.get_piece_size() == new_vocab
    for sample in (
        "summarize call transcript: Account ACC-12345678 recharge resolved.",
        "Customer: मेरा ऑर्डर अभी तक नहीं मिला।",
        "Agent: Main aapka ticket TKT-11223344 escalate kar raha hoon.",
    ):
        ids = pruned_sp.encode(sample, out_type=int) + [1]
        decoded = pruned_sp.decode(ids[:-1])
        assert len(ids) > 3 and ids[-1] == 1, f"Bad tokenization on {sample!r}: {ids}"
        assert 2 not in ids, f"Unexpected <unk> token in {sample!r}: {ids}"
        assert decoded.strip() == sample.strip(), f"Round-trip mismatch: {decoded!r} != {sample!r}"
        print(f"  Tokenizer check OK: {len(ids)} tokens -> {decoded!r}")

    # Verify forward pass produces valid loss.
    enc_ids = torch.tensor([pruned_sp.encode("summarize call transcript: hello", out_type=int) + [1]], dtype=torch.long)
    dec_ids = torch.tensor([pruned_sp.encode("Call Summary: Test.", out_type=int) + [1]], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=enc_ids, attention_mask=torch.ones_like(enc_ids), labels=dec_ids)
    assert torch.isfinite(out.loss), f"Non-finite loss: {out.loss}"
    print(f"  Forward pass check OK: loss={out.loss.item():.4f} (finite)")

    meta = {
        "base_model": base_model,
        "orig_vocab_size": orig_vocab,
        "new_vocab_size": new_vocab,
        "orig_params": orig_params,
        "new_params": new_params,
        "est_int8_mb": round(new_params / 1_000_000, 2),
        "spiece_bytes": dst_sp_path.stat().st_size,
        "corpus_unique_tokens": len(corpus_ids),
    }
    (output_dir / "prune_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prune google/mt5-small vocabulary for CallScribe.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--corpus", type=Path, nargs="*", default=[DEFAULT_CORPUS])
    parser.add_argument("--target-vocab-size", type=int, default=DEFAULT_TARGET_VOCAB_SIZE)
    args = parser.parse_args(argv)

    meta = prune_mt5_model(
        base_model=args.base_model,
        output_dir=args.output_dir,
        corpus_paths=args.corpus,
        target_vocab_size=args.target_vocab_size,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
