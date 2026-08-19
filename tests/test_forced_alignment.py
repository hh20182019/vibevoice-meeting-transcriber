from meeting_transcriber.forced_alignment import (
    ForcedAlignment,
    aligned_tokens_to_segments,
    parse_forced_alignment,
)
from meeting_transcriber.transcript import Segment


def test_parse_forced_alignment_reads_mlx_json_segments() -> None:
    raw = '{"segments":[{"text":"你","start":0.0,"end":0.08}]}'

    assert parse_forced_alignment(raw) == (ForcedAlignment("你", 0.0, 0.08),)


def test_aligned_tokens_to_segments_preserves_punctuation_and_offset() -> None:
    tokens = (
        ForcedAlignment("你", 0.0, 0.08),
        ForcedAlignment("好", 0.08, 0.24),
        ForcedAlignment("世", 1.2, 1.36),
        ForcedAlignment("界", 1.36, 1.52),
    )

    assert aligned_tokens_to_segments(tokens, "你好。世界", 2.0, 4.0) == (
        Segment(2.0, 2.24, 0, "你好。"),
        Segment(3.2, 3.52, 0, "世界"),
    )
