from __future__ import annotations

import sys
import wave
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, override

import sherpa_onnx

from meeting_transcriber.diarization_config import DiarizationConfig, DiarizationConfigurationError

if TYPE_CHECKING:
    from pathlib import Path

WAV_SAMPLE_RATE = 16_000
WAV_SAMPLE_WIDTH = 2


@dataclass(frozen=True, slots=True)
class DiarizationTurn:
    start_seconds: float
    end_seconds: float
    speaker: int


@dataclass(frozen=True, slots=True)
class DiarizationAudioError(Exception):
    path: Path
    reason: str

    @override
    def __str__(self) -> str:
        return f"diarization audio error: {self.path}: {self.reason}"


class _NativeTurn(Protocol):
    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...

    @property
    def speaker(self) -> int: ...


class _NativeResults(Protocol):
    def sort_by_start_time(self) -> Sequence[_NativeTurn]: ...


class _OfflineDiarizer(Protocol):
    def process(self, samples: Sequence[float]) -> _NativeResults: ...


type DiarizerFactory = Callable[[DiarizationConfig], _OfflineDiarizer]


def _create_sherpa_diarizer(config: DiarizationConfig) -> _OfflineDiarizer:
    sherpa_config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(config.segmentation_model)
            )
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(config.embedding_model)),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=config.num_clusters,
            threshold=config.threshold,
        ),
    )
    if not sherpa_config.validate():
        raise DiarizationConfigurationError(
            config.segmentation_model,
            "sherpa-onnx configuration is invalid",
        )
    return sherpa_onnx.OfflineSpeakerDiarization(sherpa_config)


def preflight_diarization(
    config: DiarizationConfig,
    *,
    factory: DiarizerFactory = _create_sherpa_diarizer,
) -> None:
    """Construct the configured runtime before any audio or output work begins."""
    try:
        _ = factory(config)
    except RuntimeError as error:
        raise DiarizationConfigurationError(config.segmentation_model, str(error)) from error


def run_diarization(
    wav_path: Path,
    config: DiarizationConfig,
    *,
    factory: DiarizerFactory = _create_sherpa_diarizer,
) -> tuple[DiarizationTurn, ...]:
    samples = _read_normalized_wav(wav_path)
    diarizer = factory(config)
    native_turns = diarizer.process(samples).sort_by_start_time()
    return tuple(
        DiarizationTurn(
            start_seconds=native_turn.start,
            end_seconds=native_turn.end,
            speaker=native_turn.speaker,
        )
        for native_turn in sorted(native_turns, key=lambda turn: turn.start)
    )


def _read_normalized_wav(wav_path: Path) -> array[float]:
    try:
        with wav_path.open("rb") as source:
            if source.read(4) != b"RIFF":
                raise DiarizationAudioError(wav_path, "WAV container must be RIFF little-endian")
            _ = source.seek(0)
            with wave.open(source, "rb") as reader:
                _validate_wav_header(wav_path, reader)
                frame_count = reader.getnframes()
                audio_bytes = reader.readframes(frame_count)
    except OSError as error:
        raise DiarizationAudioError(wav_path, str(error)) from error
    except wave.Error as error:
        raise DiarizationAudioError(wav_path, str(error)) from error

    expected_byte_count = frame_count * WAV_SAMPLE_WIDTH
    if len(audio_bytes) != expected_byte_count:
        raise DiarizationAudioError(wav_path, "audio frames are truncated")
    int16_samples = array("h")
    int16_samples.frombytes(audio_bytes)
    if sys.byteorder == "big":
        int16_samples.byteswap()
    return array("f", (sample / 32_768.0 for sample in int16_samples))


def _validate_wav_header(wav_path: Path, reader: wave.Wave_read) -> None:
    if reader.getcomptype() != "NONE":
        raise DiarizationAudioError(wav_path, "audio encoding must be PCM")
    if reader.getnchannels() != 1:
        raise DiarizationAudioError(wav_path, "audio must contain exactly one channel")
    if reader.getsampwidth() != WAV_SAMPLE_WIDTH:
        raise DiarizationAudioError(wav_path, "sample width must be 16-bit")
    if reader.getframerate() != WAV_SAMPLE_RATE:
        raise DiarizationAudioError(wav_path, "sample rate must be 16000 Hz")
    if reader.getnframes() == 0:
        raise DiarizationAudioError(wav_path, "audio contains no frames")
