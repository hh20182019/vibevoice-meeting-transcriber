import wave
from pathlib import Path
from typing import Final

import pytest

from meeting_transcriber.speaker_profiles import SpeakerProfileStore
from meeting_transcriber.transcript import Segment
from meeting_transcriber.voiceprints import (
    SpeakerEmbedding,
    apply_saved_speaker_labels,
    extract_speaker_embeddings,
)

SAMPLE_COUNT: Final = 32_000


class FakeConfig:
    model: str

    def __init__(self, *, model: str) -> None:
        self.model = model

    def validate(self) -> bool:
        return True


class FakeStream:
    def __init__(self) -> None:
        self.samples: list[float] = []

    def accept_waveform(self, _sample_rate: float, waveform: list[float]) -> None:
        self.samples.extend(waveform)

    def input_finished(self) -> None:
        return None


class FakeExtractor:
    def __init__(self, _config: FakeConfig) -> None:
        return None

    def create_stream(self) -> FakeStream:
        return FakeStream()

    def is_ready(self, stream: FakeStream) -> bool:
        return bool(stream.samples)

    def compute(self, _stream: FakeStream) -> list[float]:
        return [1.0, 0.0]


def _write_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes(b"\x00\x00" * SAMPLE_COUNT)


def test_extract_speaker_embeddings_uses_timestamped_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    wav_path = tmp_path / "meeting.wav"
    _write_wav(wav_path)
    monkeypatch.setattr(
        "meeting_transcriber.voiceprints.sherpa_onnx.SpeakerEmbeddingExtractorConfig",
        FakeConfig,
    )
    monkeypatch.setattr(
        "meeting_transcriber.voiceprints.sherpa_onnx.SpeakerEmbeddingExtractor",
        FakeExtractor,
    )
    segments = (
        Segment(0.0, 1.0, 0, "第一段"),
        Segment(1.0, 2.0, 1, "第二段"),
    )

    # When
    embeddings = extract_speaker_embeddings(wav_path, segments, tmp_path / "embedding.onnx")

    # Then
    assert [(item.speaker, item.vector) for item in embeddings] == [
        (0, (1.0, 0.0)),
        (1, (1.0, 0.0)),
    ]


def test_apply_saved_speaker_labels_replaces_only_matching_speakers(tmp_path: Path) -> None:
    # Given
    profiles = SpeakerProfileStore.load(tmp_path / "speaker-profiles.json")
    profiles.register("主持人", (1.0, 0.0))
    segments = (Segment(0.0, 1.0, 0, "内容"), Segment(1.0, 2.0, 1, "内容"))
    embeddings = (
        SpeakerEmbedding(0, (1.0, 0.0)),
        SpeakerEmbedding(1, (0.0, 1.0)),
    )

    # When
    labeled = apply_saved_speaker_labels(segments, embeddings, profiles)

    # Then
    assert labeled[0].speaker_label == "主持人"
    assert labeled[1].speaker_label is None


def test_apply_saved_speaker_labels_assigns_each_profile_once(tmp_path: Path) -> None:
    # Given
    profiles = SpeakerProfileStore.load(tmp_path / "speaker-profiles.json")
    profiles.register("甲", (1.0, 0.0))
    profiles.register("乙", (0.0, 1.0))
    segments = (Segment(0.0, 1.0, 0, "内容"), Segment(1.0, 2.0, 1, "内容"))
    embeddings = (
        SpeakerEmbedding(0, (1.0, 0.0)),
        SpeakerEmbedding(1, (0.8, 0.6)),
    )

    # When
    labeled = apply_saved_speaker_labels(segments, embeddings, profiles)

    # Then
    assert [segment.speaker_label for segment in labeled] == ["甲", "乙"]
