from dataclasses import dataclass
from itertools import pairwise
from typing import Final

from meeting_transcriber.diarization import DiarizationTurn
from meeting_transcriber.transcript import Segment

MIN_INTERVAL_SECONDS: Final = 1.0


@dataclass(frozen=True, slots=True)
class AssignmentDiagnostics:
    assigned_segments: int
    fallback_segments: int


def reconcile_segments(
    segments: tuple[Segment, ...],
    turns: tuple[DiarizationTurn, ...],
) -> tuple[tuple[Segment, ...], AssignmentDiagnostics]:
    ordered_turns = tuple(
        sorted(turns, key=lambda turn: (turn.start_seconds, turn.end_seconds, turn.speaker))
    )
    reconciled_segments: list[Segment] = []
    assigned_segments = 0
    fallback_segments = 0

    for segment in segments:
        if segment.end_seconds <= segment.start_seconds:
            reconciled_segments.append(segment)
            fallback_segments += 1
            continue
        overlapping_turns = tuple(
            turn
            for turn in ordered_turns
            if _overlap(segment, turn.start_seconds, turn.end_seconds)
        )
        if not overlapping_turns:
            reconciled_segments.append(segment)
            fallback_segments += 1
            continue

        assigned_segments += 1
        intervals = _speaker_intervals(segment, overlapping_turns)
        contents = _split_content(segment.content, intervals)
        reconciled_segments.extend(
            Segment(
                start_seconds=start,
                end_seconds=end,
                speaker=speaker,
                content=content,
            )
            for (start, end, speaker), content in zip(intervals, contents, strict=True)
        )

    return (
        tuple(reconciled_segments),
        AssignmentDiagnostics(
            assigned_segments=assigned_segments,
            fallback_segments=fallback_segments,
        ),
    )


def _speaker_intervals(
    segment: Segment,
    turns: tuple[DiarizationTurn, ...],
) -> tuple[tuple[float, float, int], ...]:
    boundaries = {segment.start_seconds, segment.end_seconds}
    for turn in turns:
        boundaries.add(max(segment.start_seconds, turn.start_seconds))
        boundaries.add(min(segment.end_seconds, turn.end_seconds))
    ordered_boundaries = tuple(sorted(boundaries))
    global_speaker = _choose_speaker(segment.start_seconds, segment.end_seconds, turns)
    intervals: list[tuple[float, float, int]] = []
    for start, end in pairwise(ordered_boundaries):
        if end <= start:
            continue
        speaker = _choose_speaker(start, end, turns, preferred=global_speaker)
        if intervals and intervals[-1][2] == speaker and intervals[-1][1] == start:
            previous_start, _, _ = intervals[-1]
            intervals[-1] = (previous_start, end, speaker)
        else:
            intervals.append((start, end, speaker))
    return _merge_short_intervals(tuple(intervals))


def _merge_short_intervals(
    intervals: tuple[tuple[float, float, int], ...],
) -> tuple[tuple[float, float, int], ...]:
    mutable = list(intervals)
    while len(mutable) > 1:
        short_index = min(
            range(len(mutable)), key=lambda index: mutable[index][1] - mutable[index][0]
        )
        start, end, _ = mutable[short_index]
        if end - start >= MIN_INTERVAL_SECONDS:
            break
        if short_index == 0:
            merge_index = 1
        elif short_index == len(mutable) - 1:
            merge_index = short_index - 1
        else:
            left_duration = mutable[short_index][0] - mutable[short_index - 1][0]
            right_duration = mutable[short_index + 1][1] - mutable[short_index + 1][0]
            merge_index = short_index - 1 if left_duration >= right_duration else short_index + 1
        first = min(short_index, merge_index)
        last = max(short_index, merge_index)
        merged_speaker = mutable[merge_index][2]
        mutable[first : last + 1] = [
            (mutable[first][0], mutable[last][1], merged_speaker),
        ]
    merged: list[tuple[float, float, int]] = []
    for start, end, speaker in mutable:
        if merged and merged[-1][2] == speaker and merged[-1][1] == start:
            previous_start, _, _ = merged[-1]
            merged[-1] = (previous_start, end, speaker)
        else:
            merged.append((start, end, speaker))
    return tuple(merged)


def _choose_speaker(
    start: float,
    end: float,
    turns: tuple[DiarizationTurn, ...],
    *,
    preferred: int | None = None,
) -> int:
    overlap_by_speaker: dict[int, float] = {}
    earliest_support_by_speaker: dict[int, float] = {}
    for turn in turns:
        overlap = _overlap_range(start, end, turn.start_seconds, turn.end_seconds)
        if overlap == 0.0:
            continue
        overlap_by_speaker[turn.speaker] = overlap_by_speaker.get(turn.speaker, 0.0) + overlap
        previous_start = earliest_support_by_speaker.get(turn.speaker)
        if previous_start is None or turn.start_seconds < previous_start:
            earliest_support_by_speaker[turn.speaker] = turn.start_seconds
    if not overlap_by_speaker:
        return preferred if preferred is not None else turns[0].speaker
    return min(
        overlap_by_speaker,
        key=lambda candidate: (
            -overlap_by_speaker[candidate],
            0 if candidate == preferred else 1,
            earliest_support_by_speaker[candidate],
            candidate,
        ),
    )


def _split_content(
    content: str,
    intervals: tuple[tuple[float, float, int], ...],
) -> tuple[str, ...]:
    if len(intervals) == 1:
        return (content,)
    total_duration = sum(end - start for start, end, _ in intervals)
    if not content or total_duration <= 0.0:
        return tuple(content for _ in intervals)

    boundaries = [0]
    elapsed = 0.0
    for index, (start, end, _) in enumerate(intervals[:-1], start=1):
        elapsed += end - start
        proportional_index = round(len(content) * elapsed / total_duration)
        minimum = boundaries[-1]
        maximum = len(content)
        if len(content) >= len(intervals):
            minimum += 1
            maximum -= len(intervals) - index
        boundaries.append(min(max(proportional_index, minimum), maximum))
    boundaries.append(len(content))
    return tuple(content[start:end] for start, end in pairwise(tuple(boundaries)))


def _overlap(segment: Segment, start: float, end: float) -> bool:
    return _overlap_range(segment.start_seconds, segment.end_seconds, start, end) > 0.0


def _overlap_range(
    left_start: float,
    left_end: float,
    right_start: float,
    right_end: float,
) -> float:
    return max(0.0, min(left_end, right_end) - max(left_start, right_start))
