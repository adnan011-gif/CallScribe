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


def test_select_kept_token_ids_prefers_public_frequency() -> None:
    pieces = ["<pad>", "</s>", "<unk>", "<0x0A>", "<extra_id_0>", "你好"]
    for i in range(600):
        pieces.append(f"\u2581word{i}")
    for i in range(600):
        pieces.append(f"\u2581शब्द{i}")
    piece_types = [3, 3, 2, 6, 3, 1] + [1] * 1200

    # Rare high-index English & Hindi tokens with high public frequency must beat low-index fillers.
    rare_en = 6 + 595
    rare_hi = 6 + 600 + 595
    kept = pv.select_kept_token_ids(
        pieces=pieces,
        piece_types=piece_types,
        corpus_token_ids=[10],
        target_vocab_size=1024,
        en_freq={rare_en: 50_000},
        hi_freq={rare_hi: 50_000},
    )
    assert len(kept) == 1024
    assert kept[:3] == [0, 1, 2]
    assert 3 in kept and 4 in kept and 10 in kept
    assert rare_en in kept
    assert rare_hi in kept
    assert 5 not in kept  # CJK token excluded
    assert kept == sorted(set(kept))
