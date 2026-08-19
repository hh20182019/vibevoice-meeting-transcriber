from __future__ import annotations

import wave
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from meeting_transcriber.diarization import (
    DiarizationAudioError,
    DiarizationTurn,
    preflight_diarization,
    run_diarization,
)
from meeting_transcriber.diarization_config import DiarizationConfig, DiarizationConfigurationError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class FactoryCall:
    segmentation_model: Path
    embedding_model: Path
    num_clusters: int
    threshold: float


@dataclass(frozen=True, slots=True)
class WavCase:
    sample_rate: int
    channels: int
    sample_width: int
    samples: tuple[int, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class FakeNativeTurn:
    start: float
    end: float
    speaker: int


@dataclass(frozen=True, slots=True)
class FakeResults:
    turns: tuple[FakeNativeTurn, ...]
    sort_calls: list[int]

    def sort_by_start_time(self) -> tuple[FakeNativeTurn, ...]:
        self.sort_calls.append(1)
        return tuple(sorted(self.turns, key=lambda turn: turn.start))


@dataclass(frozen=True, slots=True)
class FakeDiarizer:
    results: FakeResults
    received_samples: list[tuple[float, ...]]

    def process(self, samples: Sequence[float]) -> FakeResults:
        self.received_samples.append(tuple(samples))
        return self.results


@dataclass(frozen=True, slots=True)
class FakeFactory:
    diarizer: FakeDiarizer
    calls: list[FactoryCall]

    def __call__(self, config: DiarizationConfig) -> FakeDiarizer:
        self.calls.append(
            FactoryCall(
                segmentation_model=config.segmentation_model,
                embedding_model=config.embedding_model,
                num_clusters=config.num_clusters,
                threshold=config.threshold,
            )
        )
        return self.diarizer


def _config(tmp_path: Path) -> DiarizationConfig:
    return DiarizationConfig(
        segmentation_model=tmp_path / "segmentation.onnx",
        embedding_model=tmp_path / "embedding.onnx",
        num_clusters=-1,
        threshold=0.5,
    )


def _fake_factory(turns: tuple[FakeNativeTurn, ...]) -> tuple[FakeFactory, FakeDiarizer, list[int]]:
    sort_calls: list[int] = []
    diarizer = FakeDiarizer(
        results=FakeResults(turns=turns, sort_calls=sort_calls),
        received_samples=[],
    )
    return FakeFactory(diarizer=diarizer, calls=[]), diarizer, sort_calls


def _write_wav(
    path: Path,
    samples: tuple[int, ...],
    *,
    sample_rate: int = 16_000,
    channels: int = 1,
    sample_width: int = 2,
) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(sample_width)
        output.setframerate(sample_rate)
        frames = b"".join(
            sample.to_bytes(sample_width, "little", signed=True) for sample in samples
        )
        output.writeframes(frames)


def test_preflight_diarization_when_factory_constructs_runtime_uses_exact_config(
    tmp_path: Path,
) -> None:
    # Given
    fake_factory, _, _ = _fake_factory(())
    config = _config(tmp_path)

    # When
    preflight_diarization(config, factory=fake_factory)

    # Then
    assert fake_factory.calls == [
        FactoryCall(
            segmentation_model=config.segmentation_model,
            embedding_model=config.embedding_model,
            num_clusters=-1,
            threshold=0.5,
        )
    ]


def test_preflight_diarization_when_runtime_construction_fails_converts_error(
    tmp_path: Path,
) -> None:
    # Given
    config = _config(tmp_path)

    def corrupt_factory(_config: DiarizationConfig) -> FakeDiarizer:
        message = "Protobuf parsing failed"
        raise RuntimeError(message)

    # When / Then
    with pytest.raises(DiarizationConfigurationError) as raised:
        preflight_diarization(config, factory=corrupt_factory)

    assert raised.value.path == config.segmentation_model
    assert raised.value.reason == "Protobuf parsing failed"


def test_run_diarization_when_wav_is_valid_converts_samples_configures_and_sorts(
    tmp_path: Path,
) -> None:
    # Given
    wav_path = tmp_path / "input.wav"
    _write_wav(wav_path, (-32_768, -1, 0, 1, 32_767))
    fake_factory, fake_diarizer, sort_calls = _fake_factory(
        (
            FakeNativeTurn(start=2.0, end=3.0, speaker=1),
            FakeNativeTurn(start=0.5, end=1.0, speaker=0),
        )
    )
    config = _config(tmp_path)

    # When
    turns = run_diarization(wav_path, config, factory=fake_factory)

    # Then
    assert turns == (
        DiarizationTurn(start_seconds=0.5, end_seconds=1.0, speaker=0),
        DiarizationTurn(start_seconds=2.0, end_seconds=3.0, speaker=1),
    )
    assert fake_diarizer.received_samples == [(-1.0, -1 / 32_768, 0.0, 1 / 32_768, 32_767 / 32_768)]
    assert sort_calls == [1]
    assert fake_factory.calls == [
        FactoryCall(
            segmentation_model=config.segmentation_model,
            embedding_model=config.embedding_model,
            num_clusters=-1,
            threshold=0.5,
        )
    ]


@pytest.mark.parametrize(
    ("name", "case"),
    [
        ("wrong-rate", WavCase(24_000, 1, 2, (0,), "sample rate must be 16000 Hz")),
        (
            "wrong-channels",
            WavCase(16_000, 2, 2, (0,), "audio must contain exactly one channel"),
        ),
        ("wrong-width", WavCase(16_000, 1, 1, (0,), "sample width must be 16-bit")),
        ("empty", WavCase(16_000, 1, 2, (), "audio contains no frames")),
    ],
)
def test_run_diarization_when_wav_header_is_invalid_rejects_before_factory(
    tmp_path: Path,
    name: str,
    case: WavCase,
) -> None:
    # Given
    wav_path = tmp_path / f"{name}.wav"
    _write_wav(
        wav_path,
        case.samples,
        sample_rate=case.sample_rate,
        channels=case.channels,
        sample_width=case.sample_width,
    )
    fake_factory, fake_diarizer, _ = _fake_factory(())

    # When / Then
    with pytest.raises(DiarizationAudioError) as raised:
        _ = run_diarization(wav_path, _config(tmp_path), factory=fake_factory)

    assert raised.value.path == wav_path
    assert raised.value.reason == case.reason
    assert fake_factory.calls == []
    assert fake_diarizer.received_samples == []


def test_run_diarization_when_wav_is_not_riff_rejects_before_factory(tmp_path: Path) -> None:
    # Given
    wav_path = tmp_path / "big-endian.wav"
    _ = wav_path.write_bytes(b"RIFX\x00\x00\x00\x00WAVE")
    fake_factory, fake_diarizer, _ = _fake_factory(())

    # When / Then
    with pytest.raises(DiarizationAudioError) as raised:
        _ = run_diarization(wav_path, _config(tmp_path), factory=fake_factory)

    assert raised.value.path == wav_path
    assert raised.value.reason == "WAV container must be RIFF little-endian"
    assert fake_factory.calls == []
    assert fake_diarizer.received_samples == []
