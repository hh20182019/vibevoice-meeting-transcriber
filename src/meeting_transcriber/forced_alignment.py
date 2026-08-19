from __future__ import annotations

import json
import subprocess
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TypeGuard, cast

from meeting_transcriber.transcript import EngineOutputError, Segment

if TYPE_CHECKING:
    from pathlib import Path

MIN_TOKEN_SECONDS = 0.08
MAX_SEGMENT_SECONDS = 15.0
MAX_TOKEN_GAP_SECONDS = 0.8
SENTENCE_ENDINGS = frozenset(("。", "\uff01", "\uff1f", "\uff1b", ".", "!", "?", ";"))
CJK_RANGES: Final = (
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0x20000, 0x2A6DF),
    (0x2A700, 0x2B73F),
    (0x2B740, 0x2B81F),
    (0x2B820, 0x2CEAF),
    (0xF900, 0xFAFF),
)


@dataclass(frozen=True, slots=True)
class ForcedAlignment:
    text: str
    start_seconds: float
    end_seconds: float


def parse_forced_alignment(raw: str) -> tuple[ForcedAlignment, ...]:
    try:
        decoded = cast("object", json.loads(raw))
    except json.JSONDecodeError as error:
        raise _alignment_error(raw) from error
    if not isinstance(decoded, dict):
        raise _alignment_error(raw)
    payload = cast("dict[str, object]", decoded)
    raw_segments_value = payload.get("segments")
    if not isinstance(raw_segments_value, list):
        raise _alignment_error(raw)
    raw_segments = cast("list[object]", raw_segments_value)

    segments: list[ForcedAlignment] = []
    for raw_segment in raw_segments:
        if not isinstance(raw_segment, dict):
            raise _alignment_error(raw)
        segment_data = cast("dict[str, object]", raw_segment)
        text = segment_data.get("text")
        start = segment_data.get("start")
        end = segment_data.get("end")
        if (
            not isinstance(text, str)
            or not text
            or not _is_number(start)
            or not _is_number(end)
            or float(start) < 0.0
            or float(end) < float(start)
        ):
            raise _alignment_error(raw)
        segments.append(ForcedAlignment(text, float(start), float(end)))
    if not segments:
        raise _alignment_error(raw)
    return tuple(segments)


def run_forced_alignment(
    python_executable: Path,
    model_path: Path,
    audio_path: Path,
    text: str,
    output_path: Path,
) -> tuple[ForcedAlignment, ...]:
    if not model_path.is_dir():
        message = f"Qwen ForcedAligner model directory does not exist: {model_path}"
        raise RuntimeError(message)
    result = subprocess.run(  # noqa: S603
        [
            python_executable,
            "-m",
            "mlx_audio.stt.generate",
            "--model",
            model_path,
            "--audio",
            audio_path,
            "--output-path",
            output_path,
            "--format",
            "json",
            "--language",
            "Chinese",
            "--text",
            text,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        message = f"Qwen ForcedAligner failed: {detail[:400]}"
        raise EngineOutputError(message)
    alignment_path = output_path.with_suffix(".json")
    try:
        raw = alignment_path.read_text(encoding="utf-8")
    except OSError as error:
        message = f"Qwen ForcedAligner did not write {alignment_path}"
        raise EngineOutputError(message) from error
    return parse_forced_alignment(raw)


def aligned_tokens_to_segments(
    tokens: tuple[ForcedAlignment, ...],
    text: str,
    offset_seconds: float,
    chunk_end_seconds: float,
) -> tuple[Segment, ...]:
    units = _text_units(text)
    if len(units) != len(tokens) or any(
        unit_token != aligned.text for (unit_token, _), aligned in zip(units, tokens, strict=False)
    ):
        return (_fallback_segment(tokens, text, offset_seconds, chunk_end_seconds),)

    segments: list[Segment] = []
    current_text: list[str] = []
    current_start = 0.0
    current_end = 0.0
    for (_, display), token in zip(units, tokens, strict=True):
        token_start, token_end = _bounded_span(token, chunk_end_seconds)
        if current_text and (
            token_start - current_end > MAX_TOKEN_GAP_SECONDS
            or token_start - current_start >= MAX_SEGMENT_SECONDS
        ):
            segments.append(_make_segment(current_text, current_start, current_end, offset_seconds))
            current_text = []
        if not current_text:
            current_start = token_start
        current_text.append(display)
        current_end = max(current_end, token_end)
        if display and display[-1] in SENTENCE_ENDINGS:
            segments.append(_make_segment(current_text, current_start, current_end, offset_seconds))
            current_text = []
    if current_text:
        segments.append(_make_segment(current_text, current_start, current_end, offset_seconds))
    return tuple(segments)


def _is_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _alignment_error(raw: str) -> EngineOutputError:
    return EngineOutputError(f"Invalid Qwen ForcedAligner output: {raw[:200]}")


def _bounded_span(token: ForcedAlignment, chunk_end_seconds: float) -> tuple[float, float]:
    start = max(0.0, min(token.start_seconds, chunk_end_seconds))
    end = max(start, min(token.end_seconds, chunk_end_seconds))
    if end <= start:
        end = min(chunk_end_seconds, start + MIN_TOKEN_SECONDS)
    return start, max(start, end)


def _make_segment(
    text_parts: list[str],
    start_seconds: float,
    end_seconds: float,
    offset_seconds: float,
) -> Segment:
    return Segment(
        start_seconds=offset_seconds + start_seconds,
        end_seconds=offset_seconds + end_seconds,
        speaker=0,
        content="".join(text_parts).strip(),
    )


def _fallback_segment(
    tokens: tuple[ForcedAlignment, ...],
    text: str,
    offset_seconds: float,
    chunk_end_seconds: float,
) -> Segment:
    start, _ = _bounded_span(tokens[0], chunk_end_seconds)
    _, end = _bounded_span(tokens[-1], chunk_end_seconds)
    return Segment(
        start_seconds=offset_seconds + start,
        end_seconds=offset_seconds + end,
        speaker=0,
        content=text.strip(),
    )


def _text_units(text: str) -> list[tuple[str, str]]:
    units: list[tuple[str, str]] = []
    token_chars: list[str] = []
    display_chars: list[str] = []
    pending_prefix = ""

    def flush() -> None:
        nonlocal token_chars, display_chars
        if token_chars:
            units.append(("".join(token_chars), "".join(display_chars)))
            token_chars = []
            display_chars = []

    for char in text:
        if _is_cjk(char):
            flush()
            units.append((char, pending_prefix + char))
            pending_prefix = ""
        elif _is_kept_char(char):
            if not token_chars:
                display_chars.extend(pending_prefix)
                pending_prefix = ""
            token_chars.append(char)
            display_chars.append(char)
        else:
            flush()
            if units:
                token, display = units[-1]
                units[-1] = (token, display + char)
            else:
                pending_prefix += char
    flush()
    if pending_prefix and units:
        token, display = units[-1]
        units[-1] = (token, display + pending_prefix)
    return units


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return any(start <= code <= end for start, end in CJK_RANGES)


def _is_kept_char(char: str) -> bool:
    return char == "'" or unicodedata.category(char).startswith(("L", "N"))
