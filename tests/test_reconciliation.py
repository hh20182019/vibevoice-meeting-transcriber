from meeting_transcriber.diarization import DiarizationTurn
from meeting_transcriber.reconciliation import (
    AssignmentDiagnostics,
    reconcile_segments,
)
from meeting_transcriber.transcript import Segment


def test_reconcile_segments_when_one_turn_fully_overlaps_assigns_its_speaker() -> None:
    # Given
    segments = (Segment(start_seconds=0.0, end_seconds=10.0, speaker=7, content="完整重叠"),)
    turns = (DiarizationTurn(start_seconds=0.0, end_seconds=10.0, speaker=2),)

    # When
    reconciled, diagnostics = reconcile_segments(segments, turns)

    # Then
    assert reconciled == (
        Segment(start_seconds=0.0, end_seconds=10.0, speaker=2, content="完整重叠"),
    )
    assert diagnostics == AssignmentDiagnostics(assigned_segments=1, fallback_segments=0)


def test_reconcile_segments_when_one_speaker_has_multiple_supporting_turns_sums_overlap() -> None:
    # Given
    segments = (Segment(start_seconds=0.0, end_seconds=10.0, speaker=0, content="累计"),)
    turns = (
        DiarizationTurn(start_seconds=0.0, end_seconds=2.0, speaker=5),
        DiarizationTurn(start_seconds=3.0, end_seconds=9.0, speaker=5),
        DiarizationTurn(start_seconds=0.0, end_seconds=7.0, speaker=1),
    )

    # When
    reconciled, _ = reconcile_segments(segments, turns)

    # Then
    assert reconciled[0].speaker == 5


def test_reconcile_segments_when_duplicate_overlapping_turns_are_present_sums_each_turn() -> None:
    # Given
    segments = (Segment(start_seconds=0.0, end_seconds=5.0, speaker=0, content="重复重叠"),)
    turns = (
        DiarizationTurn(start_seconds=0.0, end_seconds=3.0, speaker=2),
        DiarizationTurn(start_seconds=0.0, end_seconds=5.0, speaker=1),
        DiarizationTurn(start_seconds=0.0, end_seconds=3.0, speaker=2),
    )

    # When
    reconciled, _ = reconcile_segments(segments, turns)

    # Then
    assert reconciled[0].speaker == 2


def test_reconcile_segments_when_two_speakers_partially_overlap_chooses_larger_total() -> None:
    # Given
    segments = (Segment(start_seconds=0.0, end_seconds=10.0, speaker=0, content="部分重叠"),)
    turns = (
        DiarizationTurn(start_seconds=0.0, end_seconds=4.0, speaker=3),
        DiarizationTurn(start_seconds=4.0, end_seconds=10.0, speaker=8),
    )

    # When
    reconciled, _ = reconcile_segments(segments, turns)

    # Then
    assert tuple(segment.speaker for segment in reconciled) == (3, 8)


def test_reconcile_segments_splits_one_asr_segment_at_speaker_changes() -> None:
    # Given
    segments = (Segment(start_seconds=0.0, end_seconds=10.0, speaker=7, content="甲乙丙丁"),)
    turns = (
        DiarizationTurn(start_seconds=0.0, end_seconds=4.0, speaker=2),
        DiarizationTurn(start_seconds=4.0, end_seconds=10.0, speaker=3),
    )

    # When
    reconciled, diagnostics = reconcile_segments(segments, turns)

    # Then
    assert reconciled == (
        Segment(start_seconds=0.0, end_seconds=4.0, speaker=2, content="甲乙"),
        Segment(start_seconds=4.0, end_seconds=10.0, speaker=3, content="丙丁"),
    )
    assert diagnostics == AssignmentDiagnostics(assigned_segments=1, fallback_segments=0)


def test_reconcile_segments_merges_short_diarization_fragments() -> None:
    # Given
    segments = (Segment(start_seconds=0.0, end_seconds=10.0, speaker=7, content="甲乙丙"),)
    turns = (
        DiarizationTurn(start_seconds=0.0, end_seconds=4.0, speaker=2),
        DiarizationTurn(start_seconds=4.0, end_seconds=4.8, speaker=3),
        DiarizationTurn(start_seconds=4.8, end_seconds=10.0, speaker=2),
    )

    # When
    reconciled, _ = reconcile_segments(segments, turns)

    # Then
    assert tuple(segment.speaker for segment in reconciled) == (2,)


def test_reconcile_segments_when_totals_tie_chooses_earliest_supporting_turn() -> None:
    # Given
    segments = (Segment(start_seconds=0.0, end_seconds=10.0, speaker=0, content="起点决胜"),)
    turns = (
        DiarizationTurn(start_seconds=1.0, end_seconds=5.0, speaker=1),
        DiarizationTurn(start_seconds=0.0, end_seconds=4.0, speaker=9),
    )

    # When
    reconciled, _ = reconcile_segments(segments, turns)

    # Then
    assert tuple(segment.speaker for segment in reconciled) == (9, 1, 9)


def test_reconcile_segments_when_totals_and_starts_tie_chooses_numeric_speaker() -> None:
    # Given
    segments = (Segment(start_seconds=0.0, end_seconds=10.0, speaker=0, content="编号决胜"),)
    turns = (
        DiarizationTurn(start_seconds=0.0, end_seconds=4.0, speaker=9),
        DiarizationTurn(start_seconds=0.0, end_seconds=4.0, speaker=1),
    )

    # When
    reconciled, _ = reconcile_segments(segments, turns)

    # Then
    assert reconciled[0].speaker == 1


def test_reconcile_segments_when_intersections_have_zero_duration_uses_fallback() -> None:
    # Given
    segments = (Segment(start_seconds=2.0, end_seconds=4.0, speaker=6, content="边界"),)
    turns = (
        DiarizationTurn(start_seconds=0.0, end_seconds=2.0, speaker=1),
        DiarizationTurn(start_seconds=3.0, end_seconds=3.0, speaker=2),
        DiarizationTurn(start_seconds=4.0, end_seconds=8.0, speaker=3),
    )

    # When
    reconciled, diagnostics = reconcile_segments(segments, turns)

    # Then
    assert reconciled == segments
    assert diagnostics == AssignmentDiagnostics(assigned_segments=0, fallback_segments=1)


def test_reconcile_segments_when_no_turn_overlaps_preserves_original_speaker() -> None:
    # Given
    segments = (Segment(start_seconds=0.0, end_seconds=1.0, speaker=4, content="回退"),)
    turns = (DiarizationTurn(start_seconds=1.0, end_seconds=2.0, speaker=9),)

    # When
    reconciled, diagnostics = reconcile_segments(segments, turns)

    # Then
    assert reconciled == segments
    assert diagnostics == AssignmentDiagnostics(assigned_segments=0, fallback_segments=1)


def test_reconcile_segments_when_turns_are_unsorted_remains_deterministic() -> None:
    # Given
    segments = (Segment(start_seconds=0.0, end_seconds=10.0, speaker=0, content="乱序"),)
    sorted_turns = (
        DiarizationTurn(start_seconds=0.0, end_seconds=4.0, speaker=2),
        DiarizationTurn(start_seconds=4.0, end_seconds=9.0, speaker=3),
    )
    unsorted_turns = tuple(reversed(sorted_turns))

    # When
    sorted_result = reconcile_segments(segments, sorted_turns)
    unsorted_result = reconcile_segments(segments, unsorted_turns)

    # Then
    assert sorted_result == unsorted_result
    assert tuple(segment.speaker for segment in unsorted_result[0]) == (2, 3)


def test_reconcile_segments_preserves_content_timestamps_and_assignment_counts() -> None:
    # Given
    segments = (
        Segment(start_seconds=1.25, end_seconds=3.75, speaker=8, content="保持原文。"),
        Segment(start_seconds=5.5, end_seconds=6.5, speaker=4, content="同样保持。"),
    )
    turns = (DiarizationTurn(start_seconds=1.25, end_seconds=3.75, speaker=2),)

    # When
    reconciled, diagnostics = reconcile_segments(segments, turns)

    # Then
    assert tuple(
        (segment.start_seconds, segment.end_seconds, segment.content) for segment in reconciled
    ) == (
        (1.25, 3.75, "保持原文。"),
        (5.5, 6.5, "同样保持。"),
    )
    assert tuple(segment.speaker for segment in reconciled) == (2, 4)
    assert diagnostics == AssignmentDiagnostics(assigned_segments=1, fallback_segments=1)


def test_reconcile_segments_when_ranges_are_non_positive_or_turns_empty_falls_back() -> None:
    # Given
    segments = (
        Segment(start_seconds=2.0, end_seconds=2.0, speaker=4, content="零时长"),
        Segment(start_seconds=6.0, end_seconds=5.0, speaker=5, content="反向"),
    )
    turns = (
        DiarizationTurn(start_seconds=8.0, end_seconds=7.0, speaker=1),
        DiarizationTurn(start_seconds=5.0, end_seconds=5.0, speaker=2),
    )

    # When
    malformed_result = reconcile_segments(segments, turns)
    empty_result = reconcile_segments(segments, ())

    # Then
    assert malformed_result == (
        segments,
        AssignmentDiagnostics(assigned_segments=0, fallback_segments=2),
    )
    assert empty_result == (
        segments,
        AssignmentDiagnostics(assigned_segments=0, fallback_segments=2),
    )
