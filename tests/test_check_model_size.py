"""Tests for scripts/check_model_size.py."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "check_model_size.py"


def run_check(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def write_sparse_file(path: Path, size_bytes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        if size_bytes > 0:
            f.seek(size_bytes - 1)
            f.write(b"\0")


def test_passes_under_100mb(tmp_path: Path) -> None:
    write_sparse_file(tmp_path / "model.bin", 99_999_000)
    write_sparse_file(tmp_path / "config.json", 500)
    write_sparse_file(tmp_path / "tokenizer.json", 499)

    result = run_check(str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "PASS:" in result.stdout
    assert "99,999,999 bytes" in result.stdout


def test_fails_at_exact_100mb(tmp_path: Path) -> None:
    write_sparse_file(tmp_path / "model.bin", 100_000_000)

    result = run_check(str(tmp_path))
    assert result.returncode == 1
    assert "FAIL:" in result.stderr
    assert "100,000,000 bytes" in result.stdout


def test_fails_over_100mb(tmp_path: Path) -> None:
    write_sparse_file(tmp_path / "model.bin", 99_000_000)
    write_sparse_file(tmp_path / "tokenizer" / "spiece.model", 2_000_000)

    result = run_check(str(tmp_path))
    assert result.returncode == 1
    assert "FAIL:" in result.stderr
    assert "101,000,000 bytes" in result.stdout


def test_counts_git_lfs_pointer_real_size(tmp_path: Path) -> None:
    pointer = (
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n"
        "size 100000000\n"
    )
    (tmp_path / "model.bin").write_text(pointer, encoding="ascii")

    result = run_check(str(tmp_path))
    assert result.returncode == 1
    assert "[LFS pointer]" in result.stdout
    assert "unpulled Git LFS pointer" in result.stderr
    assert ">= limit" in result.stderr


def test_fails_on_git_lfs_pointer_even_under_limit(tmp_path: Path) -> None:
    pointer = (
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210\n"
        "size 50000000\n"
    )
    (tmp_path / "model.bin").write_text(pointer, encoding="ascii")
    write_sparse_file(tmp_path / "config.json", 500)

    result = run_check(str(tmp_path))
    assert result.returncode == 1
    assert "[LFS pointer]" in result.stdout
    assert "50,000,500 bytes" in result.stdout
    assert "unpulled Git LFS pointer" in result.stderr
    assert "model.bin" in result.stderr
    assert "git lfs pull" in result.stderr
    assert ">= limit" not in result.stderr


def test_fails_on_empty_folder_unless_allowed(tmp_path: Path) -> None:
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")

    fail_res = run_check(str(tmp_path))
    assert fail_res.returncode == 1
    assert "no files" in fail_res.stderr

    ok_res = run_check("--allow-empty", str(tmp_path))
    assert ok_res.returncode == 0
    assert "PASS:" in ok_res.stdout


def test_fails_on_missing_dir(tmp_path: Path) -> None:
    result = run_check(str(tmp_path / "does-not-exist"))
    assert result.returncode == 1
    assert "does not exist" in result.stderr


def test_fails_on_broken_symlink(tmp_path: Path) -> None:
    write_sparse_file(tmp_path / "config.json", 100)
    os.symlink(tmp_path / "missing.bin", tmp_path / "model.bin")

    result = run_check(str(tmp_path))
    assert result.returncode == 1
    assert "broken symlinks" in result.stderr


def test_vocab_matches_spiece_passes_and_fails_on_mismatch(tmp_path: Path) -> None:
    import json
    import shutil
    import sentencepiece as spm

    src_sp = Path(__file__).resolve().parent.parent / "models" / "final" / "spiece.model"
    if not src_sp.exists():
        import pytest
        pytest.skip("models/final/spiece.model not present locally")

    shutil.copy2(src_sp, tmp_path / "spiece.model")
    sp = spm.SentencePieceProcessor(model_file=str(tmp_path / "spiece.model"))
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    (tmp_path / "shared_vocabulary.json").write_text(
        json.dumps(pieces, ensure_ascii=False), encoding="utf-8"
    )
    ok_res = run_check(str(tmp_path))
    assert ok_res.returncode == 0, ok_res.stderr

    # Corrupt a single entry (like the transformers 5.x bug).
    bad_pieces = list(pieces)
    bad_pieces[3] = "<extra_id_99>"
    (tmp_path / "shared_vocabulary.json").write_text(
        json.dumps(bad_pieces, ensure_ascii=False), encoding="utf-8"
    )
    fail_res = run_check(str(tmp_path))
    assert fail_res.returncode == 1
    assert "mismatches spiece.model" in fail_res.stderr


def test_real_models_final_vocab_matches_spiece() -> None:
    import json
    import pytest
    import sentencepiece as spm

    final_dir = Path(__file__).resolve().parent.parent / "models" / "final"
    sp_path = final_dir / "spiece.model"
    sv_path = final_dir / "shared_vocabulary.json"
    if not (sp_path.exists() and sv_path.exists()):
        pytest.skip("models/final/ not present locally")

    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    sp_pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    sv_pieces = json.loads(sv_path.read_text(encoding="utf-8"))
    assert sv_pieces == sp_pieces, "models/final/shared_vocabulary.json does not match spiece.model!"
