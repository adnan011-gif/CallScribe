#!/usr/bin/env python3
"""Prune google/mt5-small vocabulary using real English & Hindi frequency counts.

Selection strategy (reproducible & zero-leakage):
  1. Core special tokens (<pad>=0, </s>=1, <unk>=2), byte-fallback tokens (<0x00>..<0xFF>),
     and 16 <extra_id_*> sentinel tokens.
  2. CallScribe schema tokens (prompt prefix, 7 output field labels, sentiment/status words).
  3. Candidate English/ASCII/Latin/number/₹ and Devanagari tokens ranked by REAL observed
     frequency in free public English & Hindi text:
       - Helsinki-NLP/opus-100 (en-hi train parquet, cached in HF cache, ~65 MB)
       - wikimedia/wikipedia (20231101.en & 20231101.hi samples via datasets-server API)
     Balanced ~60% Latin/ASCII and ~40% Devanagari, breaking ties by SentencePiece unigram score.

Saves exact selected token IDs to --save-ids-json (e.g. configs/pruned_vocab_ids_32k.json)
so Google Colab can rebuild the exact same 32,000-token pruned model via --load-ids-json.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from typing import Iterable, Sequence
import urllib.request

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
DEFAULT_IDS_JSON = Path("configs/pruned_vocab_ids_32k.json")

_LATIN_ALLOWED_RE = re.compile(r"^[\u2581\x20-\x7e\u2013\u2014\u2018\u2019\u201c\u201d\u20b9\u00a0]+$")
_HAS_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_HAS_LATIN_RE = re.compile(r"[A-Za-z0-9]")


def is_english_or_hindi_piece(piece: str) -> bool:
    """Return True if a SentencePiece token is relevant to English, Hindi, or Hinglish."""
    if not piece:
        return False
    if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
        return True
    if _LATIN_ALLOWED_RE.match(piece):
        return True
    if _HAS_DEVANAGARI_RE.search(piece):
        cleaned = piece.replace("\u2581", "").replace(" ", "")
        return all(
            ("\u0900" <= ch <= "\u097f")
            or ch.isdigit()
            or ch in ".,?!:;/-()'\"₹"
            for ch in cleaned
        )
    return False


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


def collect_schema_texts() -> list[str]:
    return [
        "summarize call transcript:",
        "\n".join(f"{f}:" for f in OUTPUT_FIELDS),
        " ".join(SENTIMENT_VALUES),
        " ".join(CALL_STATUS_VALUES),
        DEFAULT_RESOLUTION,
        DEFAULT_NEXT_STEPS,
        "Agent: Customer: ACC- ORD- POL- TKT- INR Rs ₹ 0123456789 ****",
    ]


def select_kept_token_ids(
    pieces: Sequence[str],
    piece_types: Sequence[int] | None = None,
    corpus_token_ids: Iterable[int] = (),
    target_vocab_size: int = DEFAULT_TARGET_VOCAB_SIZE,
    keep_extra_ids: int = 16,
    en_freq: dict[int, int] | None = None,
    hi_freq: dict[int, int] | None = None,
    piece_scores: Sequence[float] | None = None,
    hi_share: float = 0.40,
) -> list[int]:
    """Select sorted original token IDs using real EN/HI frequency ranking (with score tie-break)."""
    vocab_size = len(pieces)
    if target_vocab_size < 1024 or target_vocab_size > vocab_size:
        raise ValueError(
            f"target_vocab_size must be in [1024, {vocab_size}], got {target_vocab_size}"
        )

    kept: set[int] = set()
    for special_id in (0, 1, 2):
        if special_id < vocab_size:
            kept.add(special_id)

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

    for tid in corpus_token_ids:
        if 0 <= tid < vocab_size and len(kept) < target_vocab_size:
            kept.add(tid)

    en_f = en_freq or {}
    hi_f = hi_freq or {}
    scores = piece_scores if piece_scores is not None else [0.0] * vocab_size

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

    # Hybrid ranking: 55% from REAL public EN/HI corpus frequency (opus-100 + Wikipedia),
    # 45% from original SentencePiece mC4 unigram score (retains Hinglish Romanized Hindi,
    # Indian names, numbers, and rare subwords underrepresented in opus-100 subtitles).
    hi_by_freq = sorted(hi_candidates, key=lambda i: (hi_f.get(i, 0), scores[i], -i), reverse=True)
    hi_by_score = sorted(hi_candidates, key=lambda i: (scores[i], -i), reverse=True)
    lat_by_freq = sorted(lat_candidates, key=lambda i: (en_f.get(i, 0), scores[i], -i), reverse=True)
    lat_by_score = sorted(lat_candidates, key=lambda i: (scores[i], -i), reverse=True)

    def _fill_hybrid(by_freq: list[int], by_score: list[int], quota: int, use_freq: bool) -> None:
        if quota <= 0:
            return
        added = 0
        if use_freq:
            freq_target = int(quota * 0.55)
            for tid in by_freq:
                if added >= freq_target:
                    break
                if tid not in kept:
                    kept.add(tid)
                    added += 1
        for tid in by_score:
            if added >= quota:
                break
            if tid not in kept:
                kept.add(tid)
                added += 1
        for tid in by_freq:
            if added >= quota:
                break
            if tid not in kept:
                kept.add(tid)
                added += 1

    remaining = target_vocab_size - len(kept)
    if remaining > 0:
        hi_quota = min(len(hi_candidates), int(remaining * hi_share))
        lat_quota = min(len(lat_candidates), remaining - hi_quota)
        _fill_hybrid(hi_by_freq, hi_by_score, hi_quota, use_freq=bool(hi_f))
        _fill_hybrid(lat_by_freq, lat_by_score, lat_quota, use_freq=bool(en_f))
        if len(kept) < target_vocab_size:
            for tid in lat_by_score + hi_by_score:
                if len(kept) >= target_vocab_size:
                    break
                kept.add(tid)

    return sorted(kept)


def count_public_en_hi_frequencies(
    sp,
    max_opus_rows: int = 200_000,
    wiki_rows_per_lang: int = 200,
) -> tuple[dict[int, int], dict[int, int], dict[str, int]]:
    """Count token frequencies from free public EN + HI corpora (opus-100 en-hi + Wikipedia rows)."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    en_counter: Counter[int] = Counter()
    hi_counter: Counter[int] = Counter()
    stats = {"opus_pairs": 0, "wiki_en_docs": 0, "wiki_hi_docs": 0}

    print(f"Downloading/loading Helsinki-NLP/opus-100 en-hi train parquet (up to {max_opus_rows:,} pairs)...", flush=True)
    parquet_path = hf_hub_download(
        repo_id="Helsinki-NLP/opus-100",
        filename="en-hi/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(parquet_path, columns=["translation"])
    col = table.column("translation")
    limit = min(len(col), max_opus_rows)
    for i in range(limit):
        item = col[i].as_py()
        en_txt = item.get("en") or ""
        hi_txt = item.get("hi") or ""
        if en_txt:
            en_counter.update(sp.encode(en_txt, out_type=int))
        if hi_txt:
            hi_counter.update(sp.encode(hi_txt, out_type=int))
    stats["opus_pairs"] = limit
    print(f"  opus-100 counted: {limit:,} pairs | unique EN={len(en_counter):,}, HI={len(hi_counter):,}", flush=True)

    # Supplement with Wikipedia rows for formal/utility/news vocabulary (zero large download).
    for lang, counter, stat_key in (
        ("en", en_counter, "wiki_en_docs"),
        ("hi", hi_counter, "wiki_hi_docs"),
    ):
        collected = 0
        for offset in range(0, wiki_rows_per_lang, 100):
            length = min(100, wiki_rows_per_lang - offset)
            url = (
                f"https://datasets-server.huggingface.co/rows"
                f"?dataset=wikimedia/wikipedia&config=20231101.{lang}"
                f"&split=train&offset={offset}&length={length}"
            )
            try:
                with urllib.request.urlopen(url, timeout=20) as resp:
                    data = json.load(resp)
                for row in data.get("rows", []):
                    txt = (row.get("row") or {}).get("text") or ""
                    if txt:
                        # Cap per article to avoid single huge article skewing frequency.
                        counter.update(sp.encode(txt[:4000], out_type=int))
                        collected += 1
            except Exception as exc:
                print(f"  WARN: Wikipedia {lang} offset={offset} skipped ({exc})", file=sys.stderr, flush=True)
        stats[stat_key] = collected
        print(f"  wikipedia.{lang}: {collected} articles counted", flush=True)

    return dict(en_counter), dict(hi_counter), stats


def prune_sentencepiece_proto(src_model_path: Path, dst_model_path: Path, keep_ids: Sequence[int]) -> None:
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
    target_vocab_size: int = DEFAULT_TARGET_VOCAB_SIZE,
    use_public_freq: bool = True,
    max_opus_rows: int = 200_000,
    wiki_rows_per_lang: int = 200,
    save_ids_json: Path | None = None,
    load_ids_json: Path | None = None,
) -> dict:
    from huggingface_hub import hf_hub_download
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2 as sp_pb2
    import torch
    from transformers import MT5ForConditionalGeneration

    src_sp_path = Path(hf_hub_download(repo_id=base_model, filename="spiece.model"))
    proto = sp_pb2.ModelProto()
    proto.ParseFromString(src_sp_path.read_bytes())
    pieces = [p.piece for p in proto.pieces]
    piece_types = [p.type for p in proto.pieces]
    piece_scores = [p.score for p in proto.pieces]
    orig_vocab = len(pieces)
    orig_sp = spm.SentencePieceProcessor(model_file=str(src_sp_path))

    source_stats: dict = {}
    if load_ids_json is not None:
        print(f"Loading precomputed vocab IDs from {load_ids_json}...")
        keep_ids = json.loads(load_ids_json.read_text(encoding="utf-8"))
        selection_method = f"loaded_from:{load_ids_json}"
    else:
        schema_ids: set[int] = set()
        for txt in collect_schema_texts():
            schema_ids.update(orig_sp.encode(txt, out_type=int))

        en_freq: dict[int, int] | None = None
        hi_freq: dict[int, int] | None = None
        if use_public_freq:
            en_freq, hi_freq, source_stats = count_public_en_hi_frequencies(
                orig_sp,
                max_opus_rows=max_opus_rows,
                wiki_rows_per_lang=wiki_rows_per_lang,
            )
            selection_method = "public_freq_opus100_en_hi_plus_wikipedia"
        else:
            selection_method = "spiece_score_order"

        keep_ids = select_kept_token_ids(
            pieces=pieces,
            piece_types=piece_types,
            corpus_token_ids=schema_ids,
            target_vocab_size=target_vocab_size,
            en_freq=en_freq,
            hi_freq=hi_freq,
            piece_scores=piece_scores,
        )
        if save_ids_json is not None:
            save_ids_json.parent.mkdir(parents=True, exist_ok=True)
            save_ids_json.write_text(json.dumps(keep_ids) + "\n", encoding="utf-8")
            print(f"Saved {len(keep_ids):,} selected IDs to {save_ids_json}")

    new_vocab = len(keep_ids)
    assert keep_ids[:3] == [0, 1, 2], f"Core special token IDs shifted: {keep_ids[:5]}"

    output_dir.mkdir(parents=True, exist_ok=True)
    dst_sp_path = output_dir / "spiece.model"
    prune_sentencepiece_proto(src_sp_path, dst_sp_path, keep_ids)

    print(f"Loading base model {base_model} on CPU and slicing embeddings to {new_vocab:,}...")
    model = MT5ForConditionalGeneration.from_pretrained(base_model, dtype=torch.float32)
    orig_params = sum(p.numel() for p in model.parameters())
    keep_tensor = torch.tensor(keep_ids, dtype=torch.long)

    def _slice_emb(emb_layer: torch.nn.Embedding) -> torch.nn.Embedding:
        new_emb = torch.nn.Embedding(new_vocab, emb_layer.embedding_dim, padding_idx=emb_layer.padding_idx)
        with torch.no_grad():
            new_emb.weight.copy_(emb_layer.weight.index_select(0, keep_tensor))
        return new_emb

    with torch.no_grad():
        # Reuse model.shared for both encoder and decoder embeddings (mT5 ties them to shared,
        # while lm_head is independent/untied). Keeps pruned params at ~76.8M instead of ~109.6M!
        model.shared = _slice_emb(model.shared)
        model.encoder.embed_tokens = model.shared
        model.decoder.embed_tokens = model.shared
        old_lm = model.lm_head
        new_lm = torch.nn.Linear(old_lm.in_features, new_vocab, bias=old_lm.bias is not None)
        new_lm.weight.copy_(old_lm.weight.index_select(0, keep_tensor))
        if old_lm.bias is not None and new_lm.bias is not None:
            new_lm.bias.copy_(old_lm.bias.index_select(0, keep_tensor))
        model.lm_head = new_lm

    model.config.vocab_size = new_vocab
    model.config.tie_word_embeddings = False
    model.config.pad_token_id = 0
    model.config.eos_token_id = 1
    model.config.decoder_start_token_id = 0
    model.save_pretrained(output_dir, safe_serialization=True)

    new_params = sum(p.numel() for p in model.parameters())
    pruned_sp = spm.SentencePieceProcessor(model_file=str(dst_sp_path))
    assert pruned_sp.get_piece_size() == new_vocab
    for sample in (
        "summarize call transcript: Account ACC-12345678 recharge resolved.",
        "Customer: मेरा ऑर्डर अभी तक नहीं मिला।",
        "Agent: Main aapka ticket TKT-11223344 escalate kar raha hoon.",
    ):
        ids = pruned_sp.encode(sample, out_type=int)
        decoded = pruned_sp.decode(ids)
        assert 2 not in ids, f"Unexpected <unk> token in {sample!r}"
        assert decoded.strip() == sample.strip(), f"Round-trip mismatch: {decoded!r} != {sample!r}"

    meta = {
        "base_model": base_model,
        "selection_method": selection_method,
        "source_stats": source_stats,
        "orig_vocab_size": orig_vocab,
        "new_vocab_size": new_vocab,
        "orig_params": orig_params,
        "new_params": new_params,
        "est_int8_mb": round(new_params / 1_000_000, 2),
        "spiece_bytes": dst_sp_path.stat().st_size,
    }
    (output_dir / "prune_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prune google/mt5-small vocabulary using real EN/HI frequencies.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-vocab-size", type=int, default=DEFAULT_TARGET_VOCAB_SIZE)
    parser.add_argument("--no-public-freq", action="store_true")
    parser.add_argument("--max-opus-rows", type=int, default=200_000)
    parser.add_argument("--wiki-rows-per-lang", type=int, default=200)
    parser.add_argument("--save-ids-json", type=Path, default=DEFAULT_IDS_JSON)
    parser.add_argument("--load-ids-json", type=Path, default=None)
    args = parser.parse_args(argv)

    meta = prune_mt5_model(
        base_model=args.base_model,
        output_dir=args.output_dir,
        target_vocab_size=args.target_vocab_size,
        use_public_freq=not args.no_public_freq,
        max_opus_rows=args.max_opus_rows,
        wiki_rows_per_lang=args.wiki_rows_per_lang,
        save_ids_json=args.save_ids_json if args.load_ids_json is None else None,
        load_ids_json=args.load_ids_json,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
