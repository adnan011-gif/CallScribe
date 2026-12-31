"""Lean, 100% offline CTranslate2 inference and grounding-check module for CallScribe.

Uses ONLY ctranslate2, sentencepiece, and the Python standard library —
no torch, no transformers, no network calls at runtime.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time

from callscribe.schema import OUTPUT_FIELDS

PROMPT_PREFIX = "summarize call transcript: "
EOS_TOKEN = "</s>"
MAX_MODEL_BYTES = 100_000_000
DEFAULT_MODEL_DIR = Path("models/final")
DEFAULT_MAX_INPUT_LEN = 512
DEFAULT_MAX_DECODING_LENGTH = 192

DECODING_MODES: dict[str, dict[str, float | int]] = {
    "beam4_no_penalty": {"beam_size": 4, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0},
    "greedy": {"beam_size": 1, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0},
}

_FIELD_PATTERNS: dict[str, re.Pattern[str]] = {
    name: re.compile(
        re.escape(name)
        + r":\s*(.*?)"
        + (
            r"(?=\s+" + re.escape(OUTPUT_FIELDS[i + 1]) + r":|\s*$)"
            if i + 1 < len(OUTPUT_FIELDS)
            else r"$"
        ),
        re.S,
    )
    for i, name in enumerate(OUTPUT_FIELDS)
}

_CALL_STATUS_STOP_RE = re.compile(r"(Call Status:\s*(?:Resolved|Pending|Escalated))")
_ID_RE = re.compile(
    r"\b[A-Z]{1,5}(?:-[A-Z]{1,5})+-\d{3,12}\b"
    r"|\b[A-Z]{2,5}-\d{3,12}\b"
    r"|\b[A-Z]{2,5}\d{4,10}\b"
    r"|\*{4}\d{4}\b"
)
_AMOUNT_RE = re.compile(
    r"(?:₹|Rs\.?|INR)\s*([0-9][0-9,]{1,8}(?:\.\d{1,2})?)"
    r"|([0-9][0-9,]{1,8}(?:\.\d{1,2})?)\s*(?:INR|Rs\.?|rupees?|रुपये|रुपए|रु\.?)",
    re.IGNORECASE,
)

_MONTH_MAP: dict[str, str] = {
    "jan": "jan", "january": "jan", "जनवरी": "jan",
    "feb": "feb", "february": "feb", "फरवरी": "feb",
    "mar": "mar", "march": "mar", "मार्च": "mar",
    "apr": "apr", "april": "apr", "अप्रैल": "apr",
    "may": "may", "मई": "may",
    "jun": "jun", "june": "jun", "जून": "jun",
    "jul": "jul", "july": "jul", "जुलाई": "jul",
    "aug": "aug", "august": "aug", "अगस्त": "aug",
    "sep": "sep", "sept": "sep", "september": "sep", "सितंबर": "sep", "सितम्बर": "sep",
    "oct": "oct", "october": "oct", "अक्टूबर": "oct",
    "nov": "nov", "november": "nov", "नवंबर": "nov", "नवम्बर": "nov",
    "dec": "dec", "december": "dec", "दिसंबर": "dec", "दिसम्बर": "dec",
}
_MONTH_ALT = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_DATE_DAY_MON_RE = re.compile(rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_ALT})(?!\w)", re.IGNORECASE)
_DATE_MON_DAY_RE = re.compile(rf"(?<!\w)({_MONTH_ALT})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?!\d)", re.IGNORECASE)


@dataclass
class QualityFlags:
    """Automated grounding and loop warnings for agent review."""

    ungrounded_ids: list[str] = field(default_factory=list)
    ungrounded_amounts: list[str] = field(default_factory=list)
    ungrounded_dates: list[str] = field(default_factory=list)
    repeated_phrases: list[str] = field(default_factory=list)
    hit_max_length: bool = False

    @property
    def has_warnings(self) -> bool:
        return bool(
            self.ungrounded_ids
            or self.ungrounded_amounts
            or self.ungrounded_dates
            or self.repeated_phrases
            or self.hit_max_length
        )

    def messages(self) -> list[str]:
        msgs: list[str] = []
        if self.ungrounded_ids:
            msgs.append(f"ID(s) not found in transcript: {', '.join(self.ungrounded_ids)}")
        if self.ungrounded_amounts:
            msgs.append(f"Amount(s) not found in transcript: {', '.join(self.ungrounded_amounts)}")
        if self.ungrounded_dates:
            msgs.append(f"Date(s) not found in transcript: {', '.join(self.ungrounded_dates)}")
        if self.repeated_phrases:
            msgs.append(f"Repeated phrase loop detected: {'; '.join(self.repeated_phrases)}")
        if self.hit_max_length:
            msgs.append("Output hit max length before completing Call Status.")
        return msgs


@dataclass
class SummaryResult:
    """Structured inference output plus latency, model size, and review flags."""

    fields: dict[str, str]
    raw_text: str
    truncated_text: str
    mode: str
    latency_ms: float
    model_size_bytes: int
    flags: QualityFlags

    @property
    def model_size_mb(self) -> float:
        return self.model_size_bytes / 1_000_000


def measure_model_bytes(model_dir: Path) -> int:
    """Sum non-hidden file sizes under model_dir (decimal bytes)."""
    total = 0
    for p in model_dir.rglob("*"):
        rel = p.relative_to(model_dir)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if p.is_file():
            total += p.stat().st_size
    return total


def truncate_after_status(text: str) -> str:
    """Stop output cleanly after the Call Status enum value."""
    m = _CALL_STATUS_STOP_RE.search(text)
    if m:
        return text[: m.end()].strip()
    return text.strip()


def parse_five_fields(text: str) -> dict[str, str]:
    """Extract the 5 canonical CallScribe fields from generated text."""
    parsed: dict[str, str] = {}
    for name, pat in _FIELD_PATTERNS.items():
        m = pat.search(text)
        if m:
            parsed[name] = m.group(1).strip()
    return parsed


def extract_amounts(text: str) -> set[str]:
    """Extract normalized numeric currency amounts (commas stripped)."""
    found: set[str] = set()
    for g1, g2 in _AMOUNT_RE.findall(text):
        val = (g1 or g2).replace(",", "")
        if val:
            found.add(val)
    return found


def extract_dates(text: str) -> set[tuple[str, str]]:
    """Extract normalized (day, month_abbr) date tuples across English and Hindi."""
    dates: set[tuple[str, str]] = set()
    for day, mon in _DATE_DAY_MON_RE.findall(text):
        norm = _MONTH_MAP.get(mon.lower())
        if norm:
            dates.add((str(int(day)), norm))
    for mon, day in _DATE_MON_DAY_RE.findall(text):
        norm = _MONTH_MAP.get(mon.lower())
        if norm:
            dates.add((str(int(day)), norm))
    return dates


def check_quality_flags(
    transcript: str,
    parsed_fields: dict[str, str],
    hit_max_length: bool = False,
) -> QualityFlags:
    """Flag ungrounded IDs, amounts, dates, and within-field repeated-phrase loops."""
    notes_text = " ".join(
        parsed_fields.get(k, "") for k in ("Call Summary", "Action Taken", "Next Steps")
    )
    tx_no_commas = transcript.replace(",", "")

    tx_ids = set(_ID_RE.findall(transcript))
    note_ids = set(_ID_RE.findall(notes_text))
    ungrounded_ids = sorted(note_ids - tx_ids)

    ungrounded_amounts = sorted(
        amt for amt in extract_amounts(notes_text) if amt not in tx_no_commas
    )

    tx_dates = extract_dates(transcript)
    note_dates = extract_dates(notes_text)
    ungrounded_dates = [f"{day} {mon.title()}" for day, mon in sorted(note_dates - tx_dates)]

    # Only flag repeated phrases INSIDE a single field (legitimate cross-field reuse is allowed).
    repeated_phrases: list[str] = []
    for field_name in ("Call Summary", "Action Taken", "Next Steps"):
        words = parsed_fields.get(field_name, "").lower().split()
        if len(words) >= 12:
            ng4 = Counter(tuple(words[i : i + 4]) for i in range(len(words) - 3))
            phrase, count = ng4.most_common(1)[0]
            if count >= 3:
                repeated_phrases.append(f"{field_name}: '{' '.join(phrase)}' (x{count})")
                continue
        if len(words) >= 16:
            ng6 = Counter(tuple(words[i : i + 6]) for i in range(len(words) - 5))
            phrase, count = ng6.most_common(1)[0]
            if count >= 2:
                repeated_phrases.append(f"{field_name}: '{' '.join(phrase)}' (x{count})")

    return QualityFlags(
        ungrounded_ids=ungrounded_ids,
        ungrounded_amounts=ungrounded_amounts,
        ungrounded_dates=ungrounded_dates,
        repeated_phrases=repeated_phrases,
        hit_max_length=hit_max_length,
    )


class CallScribeSummarizer:
    """Offline CPU-only CTranslate2 int8 summarizer for CallScribe."""

    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR, intra_threads: int = 0) -> None:
        import ctranslate2
        import sentencepiece as spm

        self.model_dir = Path(model_dir)
        sp_path = self.model_dir / "spiece.model"
        sv_path = self.model_dir / "shared_vocabulary.json"
        if not sp_path.exists():
            raise FileNotFoundError(f"Missing tokenizer: {sp_path}")
        if not (self.model_dir / "model.bin").exists():
            raise FileNotFoundError(f"Missing model weights: {self.model_dir / 'model.bin'}")

        self.model_size_bytes = measure_model_bytes(self.model_dir)
        self.sp = spm.SentencePieceProcessor(model_file=str(sp_path))

        if sv_path.exists():
            sv = json.loads(sv_path.read_text(encoding="utf-8"))
            sp_pieces = [self.sp.id_to_piece(i) for i in range(self.sp.get_piece_size())]
            if sv != sp_pieces:
                raise ValueError(
                    "shared_vocabulary.json does not match spiece.model; refusing to load broken vocab."
                )

        self.translator = ctranslate2.Translator(
            str(self.model_dir),
            device="cpu",
            compute_type="int8",
            intra_threads=intra_threads,
        )

    def summarize(
        self,
        transcript: str,
        mode: str = "beam4_no_penalty",
        max_input_len: int = DEFAULT_MAX_INPUT_LEN,
        max_decoding_length: int = DEFAULT_MAX_DECODING_LENGTH,
    ) -> SummaryResult:
        if mode not in DECODING_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {tuple(DECODING_MODES)}")
        cleaned = transcript.strip()
        if not cleaned:
            raise ValueError("Transcript must not be empty.")

        cfg = DECODING_MODES[mode]
        pieces = self.sp.encode(PROMPT_PREFIX + cleaned, out_type=str)[: max_input_len - 1]
        pieces.append(EOS_TOKEN)

        t0 = time.perf_counter()
        result = self.translator.translate_batch(
            [pieces],
            beam_size=int(cfg["beam_size"]),
            repetition_penalty=float(cfg["repetition_penalty"]),
            no_repeat_ngram_size=int(cfg["no_repeat_ngram_size"]),
            max_decoding_length=max_decoding_length,
            disable_unk=True,
        )[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        hyp_pieces = result.hypotheses[0]
        raw_text = self.sp.decode(hyp_pieces)
        truncated_text = truncate_after_status(raw_text)
        completed_status = bool(_CALL_STATUS_STOP_RE.search(raw_text))
        hit_max = (len(hyp_pieces) >= max_decoding_length) and (not completed_status)
        parsed = parse_five_fields(truncated_text)
        flags = check_quality_flags(cleaned, parsed, hit_max_length=hit_max)

        return SummaryResult(
            fields=parsed,
            raw_text=raw_text,
            truncated_text=truncated_text,
            mode=mode,
            latency_ms=round(latency_ms, 1),
            model_size_bytes=self.model_size_bytes,
            flags=flags,
        )
