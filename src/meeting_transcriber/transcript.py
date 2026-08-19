import json
import re
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from typing import Final, cast

ENGINE_SEGMENT_PREFIX: Final = r"^\[(?P<start>\d+(?:\.\d+)?) - (?P<end>\d+(?:\.\d+)?)\] "
ENGINE_SEGMENT_SUFFIX: Final = r"Speaker (?P<speaker>\d+): (?P<content>.+)$"
ENGINE_SEGMENT_PATTERN: Final[re.Pattern[str]] = re.compile(
    ENGINE_SEGMENT_PREFIX + ENGINE_SEGMENT_SUFFIX,
    re.MULTILINE,
)
REPEATED_CJK_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?P<unit>[\u4e00-\u9fff]{1,8}?)(?P=unit){4,}"
)
REPEATED_LATIN_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?P<unit>[A-Za-z0-9][A-Za-z0-9._-]{0,31})(?:\s+(?P=unit)){4,}",
    re.IGNORECASE,
)
EXPORT_HEADER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^SPEAKER_(?P<speaker>\d+)\s+\d+:\d{2}:\d{2}$"
)
TRANSCRIPT_HEADER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^(?P<label>\S+)\s+\d+:\d{2}:\d{2}$"
)


@dataclass(frozen=True, slots=True)
class Segment:
    start_seconds: float
    end_seconds: float
    speaker: int
    content: str
    speaker_label: str | None = None


@dataclass(frozen=True, slots=True)
class SpeakerSummary:
    distribution: tuple[tuple[int, int], ...]
    turns: int
    dominant_ratio: float


@dataclass(frozen=True, slots=True)
class Comparison:
    generated_speakers: int
    reference_speakers: int
    generated_segments: int
    reference_segments: int
    generated_characters: int
    reference_characters: int
    edit_distance: int
    similarity: float


class EngineOutputError(Exception):
    pass


DOMINANT_SPEAKER_WARNING_RATIO: Final = 0.85


def summarize_speakers(segments: tuple[Segment, ...]) -> SpeakerSummary:
    counts = Counter(segment.speaker for segment in segments)
    distribution = tuple(sorted(counts.items()))
    turns = sum(current.speaker != previous.speaker for previous, current in pairwise(segments))
    dominant_ratio = 0.0 if not segments else max(counts.values()) / len(segments)
    return SpeakerSummary(
        distribution=distribution,
        turns=turns,
        dominant_ratio=dominant_ratio,
    )


def speaker_quality_warning(summary: SpeakerSummary) -> str | None:
    if summary.dominant_ratio < DOMINANT_SPEAKER_WARNING_RATIO:
        return None
    return f"主说话人占有效语音段 {summary.dominant_ratio:.2%}, 说话人标签需要人工复核。"


def _normalize_content(content: str) -> str:
    normalized = REPEATED_CJK_PATTERN.sub(
        lambda match: match.group("unit") * 2,
        content,
    )
    return REPEATED_LATIN_PATTERN.sub(
        lambda match: f"{match.group('unit')} {match.group('unit')}",
        normalized,
    ).strip()


def parse_engine_output(raw: str) -> tuple[Segment, ...]:
    segments = tuple(
        Segment(
            start_seconds=float(match.group("start")),
            end_seconds=float(match.group("end")),
            speaker=int(match.group("speaker")),
            content=_normalize_content(match.group("content")),
        )
        for match in ENGINE_SEGMENT_PATTERN.finditer(raw)
    )
    if not segments:
        raise _engine_output_error(raw)
    return segments


def parse_mlx_json(raw: str, *, allow_empty: bool = False) -> tuple[Segment, ...]:
    try:
        decoded = cast("object", json.loads(raw))
    except json.JSONDecodeError as error:
        raise _engine_output_error(raw) from error
    if not isinstance(decoded, dict):
        raise _engine_output_error(raw)
    payload = cast("dict[str, object]", decoded)

    raw_segments_value = payload.get("segments")
    if not isinstance(raw_segments_value, list):
        raise _engine_output_error(raw)
    raw_segments = cast("list[object]", raw_segments_value)

    segments: list[Segment] = []
    for raw_segment in raw_segments:
        if not isinstance(raw_segment, dict):
            raise _engine_output_error(raw)
        segment_data = cast("dict[str, object]", raw_segment)
        start = segment_data.get("start")
        end = segment_data.get("end")
        speaker = segment_data.get("speaker_id")
        content = segment_data.get("text")
        if speaker is None:
            # VibeVoice emits non-speech markers (silence, noise, sounds) without a
            # speaker id. They are not transcript segments and must be skipped.
            continue
        if (
            not isinstance(start, int | float)
            or not isinstance(end, int | float)
            or not isinstance(speaker, int)
            or not isinstance(content, str)
        ):
            raise _engine_output_error(raw)
        segments.append(
            Segment(
                start_seconds=float(start),
                end_seconds=float(end),
                speaker=speaker,
                content=_normalize_content(content),
            )
        )
    if not segments and not allow_empty:
        raise _engine_output_error(raw)
    return tuple(segments)


def parse_qwen_text(
    raw: str,
    start_seconds: float,
    end_seconds: float,
    *,
    allow_empty: bool = False,
) -> tuple[Segment, ...]:
    content = _normalize_content(raw)
    if not content:
        if allow_empty:
            return ()
        raise _engine_output_error(raw)
    return (
        Segment(
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            speaker=0,
            content=content,
        ),
    )


def _engine_output_error(raw: str) -> EngineOutputError:
    return EngineOutputError(f"ASR backend did not return speaker segments: {raw[:200]}")


def format_transcript(segments: tuple[Segment, ...]) -> str:
    rendered: list[str] = []
    for segment in segments:
        total_seconds = int(segment.start_seconds)
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        label = segment.speaker_label or f"SPEAKER_{segment.speaker:02d}"
        header = f"{label} {hours}:{minutes:02d}:{seconds:02d}\n"
        rendered.append(header + segment.content + "\n")
    return "".join(rendered)


def extract_transcript_labels(raw: str) -> tuple[str, ...]:
    return tuple(
        match.group("label")
        for line in raw.splitlines()
        if (match := TRANSCRIPT_HEADER_PATTERN.fullmatch(line.strip())) is not None
    )


def compare_transcripts(generated: str, reference: str) -> Comparison:
    generated_text, generated_speakers, generated_segments = _extract_export(generated)
    reference_text, reference_speakers, reference_segments = _extract_export(reference)
    edit_distance = _levenshtein_distance(generated_text, reference_text)
    denominator = max(len(generated_text), len(reference_text))
    similarity = 1.0 if denominator == 0 else round(1 - edit_distance / denominator, 4)
    return Comparison(
        generated_speakers=len(generated_speakers),
        reference_speakers=len(reference_speakers),
        generated_segments=generated_segments,
        reference_segments=reference_segments,
        generated_characters=len(generated_text),
        reference_characters=len(reference_text),
        edit_distance=edit_distance,
        similarity=similarity,
    )


def _extract_export(raw: str) -> tuple[str, frozenset[int], int]:
    speakers: set[int] = set()
    content_lines: list[str] = []
    segment_count = 0
    for line in raw.splitlines():
        header = EXPORT_HEADER_PATTERN.fullmatch(line.strip())
        if header is not None:
            speakers.add(int(header.group("speaker")))
            segment_count += 1
        elif line.strip():
            content_lines.append(line.strip())
    normalized = re.sub(r"[\W_]+", "", "".join(content_lines))
    return normalized, frozenset(speakers), segment_count


def _levenshtein_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_character in enumerate(right, start=1):
            insertion = current[right_index - 1] + 1
            deletion = previous[right_index] + 1
            substitution = previous[right_index - 1] + (left_character != right_character)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]
