"""Tests for scripts/prune_mt5_vocab.py (no network downloads)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import prune_mt5_vocab as pv  # noqa: E402


def test_is_english_or_hindi_piece() -> None:
    assert pv.is_english_or_hindi_piece("\u2581hello")
    assert pv.is_english_or_hindi_piece("\u2581ऑर्डर")
    assert pv.is_english_or_hindi_piece("<0x0A>")
    assert not pv.is_english_or_hindi_piece("\u2581你好")
    assert not pv.is_english_or_hindi_piece("\u2581привет")


def test_select_kept_token_ids_preserves_specials_bytes_and_corpus() -> None:
    pieces = ["<pad>", "</s>", "<unk>", "<0x0A>", "<extra_id_0>", "你好"]
    # Add English & Devanagari fillers so vocab exceeds 1024.
    for i in range(600):
        pieces.append(f"\u2581word{i}")
    for i in range(600):
        pieces.append(f"\u2581शब्द{i}")
    piece_types = [3, 3, 2, 6, 3, 1] + [1] * 1200

    kept = pv.select_kept_token_ids(
        pieces=pieces,
        piece_types=piece_types,
        corpus_token_ids=[5, 10, 610],  # includes rare token id 5
        target_vocab_size=1024,
    )
    assert len(kept) == 1024
    assert kept[:3] == [0, 1, 2]
    assert 3 in kept  # byte fallback
    assert 4 in kept  # extra_id_0
    assert 5 in kept and 10 in kept and 610 in kept  # corpus tokens preserved
    assert kept == sorted(set(kept))
