from collections.abc import Generator
from contextlib import contextmanager

import pytest

from meeting_transcriber.transcript import (
    EngineOutputError,
    Segment,
    compare_transcripts,
    format_transcript,
    parse_engine_output,
    parse_mlx_json,
    speaker_quality_warning,
    summarize_speakers,
)


def test_parse_engine_output_when_two_speakers_are_present() -> None:
    # Given
    raw = "[0.00 - 5.25] Speaker 1: 大家好。\n[5.25 - 8.00] Speaker 0: 开始吧。\n"

    # When
    segments = parse_engine_output(raw)

    # Then
    assert segments == (
        Segment(start_seconds=0.0, end_seconds=5.25, speaker=1, content="大家好。"),
        Segment(start_seconds=5.25, end_seconds=8.0, speaker=0, content="开始吧。"),
    )


def test_parse_engine_output_when_no_segments_are_returned() -> None:
    # Given
    raw = "model emitted plain text without timestamps"

    # When / Then
    with pytest.raises(EngineOutputError, match="did not return speaker segments"):
        _ = parse_engine_output(raw)


def test_engine_output_error_can_carry_a_traceback() -> None:
    # Given
    error = EngineOutputError("plain text")

    @contextmanager
    def managed_scope() -> Generator[None]:
        yield

    # When / Then
    with pytest.raises(EngineOutputError), managed_scope():
        raise error


def test_parse_mlx_json_when_two_speakers_are_present() -> None:
    # Given
    raw = (
        '{"segments":['
        '{"text":"大家好。","start":0.0,"end":5.25,"speaker_id":1},'
        '{"text":"[Noise]","start":5.25,"end":6.0},'
        '{"text":"[Environmental Sounds]","start":6.0,"end":6.5},'
        '{"text":"[Unintelligible Speech]","start":6.5,"end":7.0},'
        '{"text":"开始吧。","start":7.0,"end":8.0,"speaker_id":0}'
        "]}"
    )

    # When
    segments = parse_mlx_json(raw)

    # Then
    assert segments == (
        Segment(start_seconds=0.0, end_seconds=5.25, speaker=1, content="大家好。"),
        Segment(start_seconds=7.0, end_seconds=8.0, speaker=0, content="开始吧。"),
    )


def test_parse_mlx_json_skips_human_sounds_without_speaker() -> None:
    # Given
    raw = (
        '{"segments":['
        '{"text":"好。","start":0.0,"end":1.29,"speaker_id":0},'
        '{"text":"[Human Sounds]","start":1.29,"end":3.64},'
        '{"text":"继续。","start":3.64,"end":8.57,"speaker_id":0}'
        "]}"
    )

    # When
    segments = parse_mlx_json(raw)

    # Then
    assert segments == (
        Segment(start_seconds=0.0, end_seconds=1.29, speaker=0, content="好。"),
        Segment(start_seconds=3.64, end_seconds=8.57, speaker=0, content="继续。"),
    )


def test_parse_mlx_json_skips_silence_without_speaker() -> None:
    # Given: VibeVoice emits [Silence] without a speaker id; it must not crash or
    # be treated as a transcript segment.
    raw = (
        '{"segments":['
        '{"text":"嗯。","start":0.0,"end":1.29,"speaker_id":0},'
        '{"text":"[Silence]","start":430.36,"end":432.75},'
        '{"text":"继续。","start":432.75,"end":435.0,"speaker_id":0}'
        "]}"
    )

    # When
    segments = parse_mlx_json(raw)

    # Then
    assert segments == (
        Segment(start_seconds=0.0, end_seconds=1.29, speaker=0, content="嗯。"),
        Segment(start_seconds=432.75, end_seconds=435.0, speaker=0, content="继续。"),
    )


def test_parse_mlx_json_collapses_pathological_repeated_words() -> None:
    # Given: the model gets stuck repeating a short word in one segment.
    raw = '{"segments":[{"text":"那个那个那个那个那个","start":0.0,"end":4.0,"speaker_id":0}]}'

    # When
    segments = parse_mlx_json(raw)

    # Then: keep a natural double repetition, but drop the generated loop.
    assert segments == (Segment(start_seconds=0.0, end_seconds=4.0, speaker=0, content="那个那个"),)


def test_summarize_speakers_when_one_speaker_dominates() -> None:
    # Given
    segments = (
        Segment(start_seconds=0.0, end_seconds=1.0, speaker=0, content="一"),
        Segment(start_seconds=1.0, end_seconds=2.0, speaker=0, content="二"),
        Segment(start_seconds=2.0, end_seconds=3.0, speaker=1, content="三"),
        Segment(start_seconds=3.0, end_seconds=4.0, speaker=0, content="四"),
    )

    # When
    summary = summarize_speakers(segments)

    # Then
    assert summary.distribution == ((0, 3), (1, 1))
    assert summary.turns == 2
    assert summary.dominant_ratio == 0.75
    assert speaker_quality_warning(summary) is None


def test_speaker_quality_warning_when_single_speaker_dominates() -> None:
    # Given
    segments = tuple(
        Segment(
            start_seconds=index,
            end_seconds=index + 1,
            speaker=0 if index < 9 else 1,
            content="语音",
        )
        for index in range(10)
    )

    # When
    warning = speaker_quality_warning(summarize_speakers(segments))

    # Then
    assert warning == "主说话人占有效语音段 90.00%, 说话人标签需要人工复核。"


def test_format_transcript_when_segments_have_fractional_seconds() -> None:
    # Given
    segments = (
        Segment(start_seconds=0.0, end_seconds=5.25, speaker=1, content="大家好。"),
        Segment(start_seconds=65.8, end_seconds=68.0, speaker=0, content="开始吧。"),
    )

    # When
    rendered = format_transcript(segments)

    # Then
    assert rendered == ("SPEAKER_01 0:00:00\n大家好。\nSPEAKER_00 0:01:05\n开始吧。\n")


@pytest.mark.parametrize(
    ("generated", "reference", "expected_distance", "expected_similarity"),
    [
        (
            "SPEAKER_00 0:00:00\n项目开始。\n",
            "SPEAKER_00 0:00:00\n项目开始。\n",
            0,
            1.0,
        ),
        (
            "SPEAKER_00 0:00:00\n项目开始。\n",
            "SPEAKER_00 0:00:00\n项目结束。\n",
            2,
            0.5,
        ),
    ],
)
def test_compare_transcripts_when_text_differs(
    generated: str,
    reference: str,
    expected_distance: int,
    expected_similarity: float,
) -> None:
    # Given
    expected_segments = 1

    # When
    comparison = compare_transcripts(generated, reference)

    # Then
    assert comparison.generated_segments == expected_segments
    assert comparison.reference_segments == expected_segments
    assert comparison.generated_speakers == 1
    assert comparison.reference_speakers == 1
    assert comparison.edit_distance == expected_distance
    assert comparison.similarity == expected_similarity
