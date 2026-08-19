from __future__ import annotations

import sys
import wave
from array import array
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

import sherpa_onnx

if TYPE_CHECKING:
    from pathlib import Path

    from meeting_transcriber.speaker_profiles import SpeakerProfileStore
    from meeting_transcriber.transcript import Segment

WAV_SAMPLE_WIDTH: Final = 2
MIN_EMBEDDING_SAMPLES: Final = 16_000
WAV_ERROR: Final = "声纹音频必须是单声道 16-bit PCM WAV"
MODEL_ERROR: Final = "声纹模型配置无效"


@dataclass(frozen=True, slots=True)
class SpeakerEmbedding:
    speaker: int
    vector: tuple[float, ...]


def extract_speaker_embeddings(
    wav_path: Path,
    segments: tuple[Segment, ...],
    model_path: Path,
) -> tuple[SpeakerEmbedding, ...]:
    sample_rate, samples = _read_wav(wav_path)
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model_path))
    if not config.validate():
        raise RuntimeError(MODEL_ERROR)
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
    samples_by_speaker: dict[int, list[float]] = {}
    for segment in segments:
        start = max(0, int(segment.start_seconds * sample_rate))
        end = min(len(samples), int(segment.end_seconds * sample_rate))
        if end <= start:
            continue
        samples_by_speaker.setdefault(segment.speaker, []).extend(samples[start:end])

    embeddings: list[SpeakerEmbedding] = []
    for speaker, speaker_samples in sorted(samples_by_speaker.items()):
        if len(speaker_samples) < MIN_EMBEDDING_SAMPLES:
            continue
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate, speaker_samples)
        stream.input_finished()
        if not extractor.is_ready(stream):
            continue
        vector = tuple(float(value) for value in extractor.compute(stream))
        if vector:
            embeddings.append(SpeakerEmbedding(speaker=speaker, vector=vector))
    return tuple(embeddings)


def apply_saved_speaker_labels(
    segments: tuple[Segment, ...],
    embeddings: tuple[SpeakerEmbedding, ...],
    profiles: SpeakerProfileStore,
) -> tuple[Segment, ...]:
    matches = profiles.match_distinct(tuple(embedding.vector for embedding in embeddings))
    labels = {
        embedding.speaker: match for embedding, match in zip(embeddings, matches, strict=True)
    }
    return tuple(
        replace(segment, speaker_label=labels.get(segment.speaker)) for segment in segments
    )


def _read_wav(wav_path: Path) -> tuple[int, tuple[float, ...]]:
    try:
        with wave.open(str(wav_path), "rb") as source:
            if (
                source.getnchannels() != 1
                or source.getsampwidth() != WAV_SAMPLE_WIDTH
                or source.getcomptype() != "NONE"
            ):
                raise ValueError(WAV_ERROR)
            sample_rate = source.getframerate()
            raw_audio = source.readframes(source.getnframes())
    except (OSError, wave.Error) as error:
        raise ValueError(WAV_ERROR) from error
    int16_samples = array("h")
    int16_samples.frombytes(raw_audio)
    if sys.byteorder == "big":
        int16_samples.byteswap()
    return sample_rate, tuple(sample / 32_768.0 for sample in int16_samples)
