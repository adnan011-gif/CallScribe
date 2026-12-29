#!/usr/bin/env python3
"""Measure a model folder's total size and fail if it meets or exceeds a limit.

By default, checks ``models/final`` against a strict decimal limit of
100 MB (100,000,000 bytes). Exits with status 0 only when the folder exists,
contains at least one non-hidden file (or symlink target), has no broken
symlinks, contains no unpulled Git LFS pointer files, and its total size is
strictly less than the limit.

Git LFS pointer files are detected, their referenced object sizes are shown in
the report, and the check fails so unpulled weights cannot pass silently.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Sequence

BYTES_PER_MB = 1_000_000
BYTES_PER_MIB = 1_024 * 1_024
DEFAULT_MODEL_DIR = Path("models/final")
DEFAULT_MAX_BYTES = 100_000_000
DEFAULT_MAX_MB = DEFAULT_MAX_BYTES / BYTES_PER_MB
LFS_POINTER_HEADER = "version https://git-lfs.github.com/spec/v1"
LFS_POINTER_MAX_BYTES = 1024


@dataclass(frozen=True)
class FileEntry:
    relative_path: Path
    size_bytes: int
    is_lfs_pointer: bool = False


def parse_lfs_pointer_size(path: Path, raw_size: int) -> int | None:
    """Return the referenced LFS object size if ``path`` is a Git LFS pointer."""
    if raw_size > LFS_POINTER_MAX_BYTES:
        return None
    try:
        content = path.read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError):
        return None

    lines = content.strip().splitlines()
    if not lines or lines[0].strip() != LFS_POINTER_HEADER:
        return None

    for line in lines[1:]:
        if line.startswith("size "):
            value = line[5:].strip()
            if value.isdigit():
                return int(value)
    return None


def measure_model_dir(model_dir: Path, include_hidden: bool = False) -> tuple[list[FileEntry], list[Path]]:
    """Walk ``model_dir`` and return (entries, broken_symlinks)."""
    entries: list[FileEntry] = []
    broken_symlinks: list[Path] = []

    for path in sorted(model_dir.rglob("*")):
        rel = path.relative_to(model_dir)
        if not include_hidden and any(part.startswith(".") for part in rel.parts):
            continue

        if path.is_symlink() and not path.exists():
            broken_symlinks.append(rel)
            continue

        if path.is_file():
            raw_size = path.stat().st_size
            lfs_size = parse_lfs_pointer_size(path, raw_size)
            if lfs_size is not None:
                entries.append(FileEntry(rel, lfs_size, is_lfs_pointer=True))
            else:
                entries.append(FileEntry(rel, raw_size, is_lfs_pointer=False))

    return entries, broken_symlinks


def format_report(
    model_dir: Path,
    entries: Sequence[FileEntry],
    max_bytes: int,
) -> str:
    total_bytes = sum(entry.size_bytes for entry in entries)
    total_mb = total_bytes / BYTES_PER_MB
    total_mib = total_bytes / BYTES_PER_MIB
    limit_mb = max_bytes / BYTES_PER_MB
    limit_mib = max_bytes / BYTES_PER_MIB

    lines = [f"Model folder: {model_dir}"]
    lines.append(f"Files ({len(entries)}):")
    for entry in entries:
        mb = entry.size_bytes / BYTES_PER_MB
        tag = " [LFS pointer]" if entry.is_lfs_pointer else ""
        lines.append(f"  - {entry.relative_path}: {entry.size_bytes:,} bytes ({mb:.3f} MB){tag}")

    lines.append(
        f"Total size: {total_bytes:,} bytes ({total_mb:.3f} MB / {total_mib:.3f} MiB)"
    )
    lines.append(
        f"Limit:      < {max_bytes:,} bytes ({limit_mb:.3f} MB / {limit_mib:.3f} MiB)"
    )
    return "\n".join(lines)


def verify_vocab_matches_spiece(model_dir: Path) -> str | None:
    """Return an error message if shared_vocabulary.json and spiece.model disagree."""
    sv_path = model_dir / "shared_vocabulary.json"
    sp_path = model_dir / "spiece.model"
    if not (sv_path.exists() and sp_path.exists()):
        return None
    try:
        sv = json.loads(sv_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"could not read shared_vocabulary.json: {exc}"
    if not isinstance(sv, list):
        return "shared_vocabulary.json must be a JSON array of token strings"
    try:
        import sentencepiece as spm
    except ImportError:
        return "sentencepiece is required to verify shared_vocabulary.json against spiece.model"
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    sp_pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    if len(sv) != len(sp_pieces):
        return (
            f"shared_vocabulary.json length ({len(sv)}) != "
            f"spiece.model size ({len(sp_pieces)})"
        )
    mismatches = [i for i, (a, b) in enumerate(zip(sv, sp_pieces)) if a != b]
    if mismatches:
        first = mismatches[0]
        return (
            f"shared_vocabulary.json mismatches spiece.model at {len(mismatches)}/{len(sp_pieces)} "
            f"positions (first diff at index {first}: shared_vocab={sv[first]!r}, spiece={sp_pieces[first]!r})"
        )
    return None


def check_model_dir(
    model_dir: Path,
    max_bytes: int,
    allow_empty: bool = False,
    include_hidden: bool = False,
) -> int:
    if max_bytes <= 0:
        print(f"FAIL: size limit must be positive, got {max_bytes} bytes.", file=sys.stderr)
        return 1

    if not model_dir.exists():
        print(f"FAIL: model folder does not exist: {model_dir}", file=sys.stderr)
        return 1

    if not model_dir.is_dir():
        print(f"FAIL: path is not a directory: {model_dir}", file=sys.stderr)
        return 1

    entries, broken_symlinks = measure_model_dir(model_dir, include_hidden=include_hidden)

    if broken_symlinks:
        print("FAIL: broken symlinks detected in model folder:", file=sys.stderr)
        for rel in broken_symlinks:
            print(f"  - {rel}", file=sys.stderr)
        return 1

    if not entries and not allow_empty:
        print(
            f"FAIL: model folder contains no files: {model_dir}",
            file=sys.stderr,
        )
        return 1

    print(format_report(model_dir, entries, max_bytes))

    failed = False
    lfs_pointers = [entry for entry in entries if entry.is_lfs_pointer]
    if lfs_pointers:
        print(
            "FAIL: unpulled Git LFS pointer file(s) detected (run 'git lfs pull'):",
            file=sys.stderr,
        )
        for entry in lfs_pointers:
            print(f"  - {entry.relative_path}", file=sys.stderr)
        failed = True

    total_bytes = sum(entry.size_bytes for entry in entries)
    if total_bytes >= max_bytes:
        over_bytes = total_bytes - max_bytes
        print(
            f"FAIL: model folder is >= limit by {over_bytes:,} bytes "
            f"({over_bytes / BYTES_PER_MB:.3f} MB).",
            file=sys.stderr,
        )
        failed = True

    if not lfs_pointers:
        vocab_err = verify_vocab_matches_spiece(model_dir)
        if vocab_err:
            print(f"FAIL: {vocab_err}", file=sys.stderr)
            failed = True

    if failed:
        return 1

    remaining_bytes = max_bytes - total_bytes
    print(
        f"PASS: model folder is strictly under limit "
        f"({remaining_bytes:,} bytes / {remaining_bytes / BYTES_PER_MB:.3f} MB headroom)."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure a model folder (weights, tokenizer, config) and exit non-zero "
            "if its total size is 100 MB (100,000,000 bytes) or more."
        )
    )
    parser.add_argument(
        "model_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Path to model folder (default: {DEFAULT_MODEL_DIR})",
    )
    parser.add_argument(
        "--max-mb",
        type=float,
        default=None,
        help=(
            "Strict upper limit in decimal MB "
            f"(1 MB = 1,000,000 bytes; default: {DEFAULT_MAX_MB:g} MB / {DEFAULT_MAX_BYTES:,} bytes)"
        ),
    )
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Allow an empty model folder to pass (default: fail when empty).",
    )
    parser.add_argument(
        "--include-hidden",
        action="store_true",
        help="Include dotfiles (e.g. .gitkeep) in the measurement.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_mb is None:
        max_bytes = DEFAULT_MAX_BYTES
    else:
        if args.max_mb <= 0:
            print(f"FAIL: --max-mb must be positive, got {args.max_mb}.", file=sys.stderr)
            return 1
        max_bytes = round(args.max_mb * BYTES_PER_MB)
    return check_model_dir(
        model_dir=args.model_dir,
        max_bytes=max_bytes,
        allow_empty=args.allow_empty,
        include_hidden=args.include_hidden,
    )


if __name__ == "__main__":
    raise SystemExit(main())
