import math
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final, Literal, assert_never

from meeting_transcriber.diarization import DiarizationTurn, preflight_diarization, run_diarization
from meeting_transcriber.diarization_config import (
    DiarizationConfig,
    DiarizationConfigurationError,
)
from meeting_transcriber.forced_alignment import (
    aligned_tokens_to_segments,
    run_forced_alignment,
)
from meeting_transcriber.reconciliation import AssignmentDiagnostics, reconcile_segments
from meeting_transcriber.speaker_profiles import SpeakerProfileStore
from meeting_transcriber.transcript import (
    Comparison,
    EngineOutputError,
    Segment,
    SpeakerSummary,
    compare_transcripts,
    format_transcript,
    parse_mlx_json,
    parse_qwen_text,
    speaker_quality_warning,
    summarize_speakers,
)
from meeting_transcriber.voiceprints import (
    SpeakerEmbedding,
    apply_saved_speaker_labels,
    extract_speaker_embeddings,
)

DEFAULT_CONTEXT = "中文商务会议, 多位说话人, 讨论邮件、项目进度、报价和时间安排。"
CHUNK_SECONDS: Final = 3 * 60
ENGINE_GEN_KWARGS: Final = (
    '{"temperature":0.0,"repetition_penalty":1.1,"repetition_context_size":100}'
)
ENGINE_MAX_TOKENS: Final = 8192
ERROR_READ_DURATION: Final = "Failed to read audio duration"
ERROR_NO_SEGMENTS: Final = "ASR backend did not return speaker segments"
VOICEPRINT_MODEL_ERROR: Final = "声纹模型文件不存在"
type ProgressCallback = Callable[[int, str], None]
type AsrBackend = Literal["vibevoice", "qwen"]


@dataclass(frozen=True, slots=True)
class Toolchain:
    ffmpeg: Path
    ffprobe: Path
    engine: Path
    model: str
    asr_backend: AsrBackend = "vibevoice"
    forced_aligner_model: Path | None = None


@dataclass(frozen=True, slots=True)
class QwenChunk:
    start_seconds: float
    end_seconds: float
    wav_path: Path
    text: str


@dataclass(frozen=True, slots=True)
class TranscriptionConfig:
    input_path: Path
    output_path: Path
    reference_path: Path | None
    toolchain: Toolchain
    hotwords: str | None = None
    progress_callback: ProgressCallback | None = None
    diarization_model_dir: Path | None = None
    diarization_num_clusters: int = -1
    voiceprint_model_path: Path | None = None
    speaker_profiles_path: Path | None = None


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    output_path: Path
    report_path: Path | None
    segments: int
    speakers: int
    speaker_summary: SpeakerSummary
    quality_warning: str | None
    comparison: Comparison | None
    diarization_enabled: bool
    diarization_assigned_segments: int
    diarization_fallback_segments: int
    segments_data: tuple[Segment, ...]
    speaker_embeddings: tuple[SpeakerEmbedding, ...]


def _probe_duration(ffprobe: Path, wav_path: Path) -> float:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1",
            wav_path,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    for line in result.stdout.splitlines():
        if line.startswith("duration="):
            try:
                return float(line.split("=", 1)[1])
            except ValueError:
                break
    raise EngineOutputError(ERROR_READ_DURATION)


def _engine_context(hotwords: str | None) -> str:
    if hotwords is None:
        return DEFAULT_CONTEXT
    raw_terms = tuple(
        term.strip() for term in hotwords.replace(",", "\n").splitlines() if term.strip()
    )
    terms = tuple(dict.fromkeys(raw_terms))
    if not terms:
        return DEFAULT_CONTEXT
    return (
        f"{DEFAULT_CONTEXT}\n"
        "仅当录音中实际说到时才使用以下术语, 不要为了匹配术语而改写其他词: " + "、".join(terms)
    )


def _report_progress(config: TranscriptionConfig, percent: int, stage: str) -> None:
    if config.progress_callback is not None:
        config.progress_callback(percent, stage)


def _write_qwen_hotwords(hotwords: str | None, target: Path) -> Path | None:
    if hotwords is None:
        return None
    terms = tuple(
        dict.fromkeys(
            term.strip() for term in hotwords.replace(",", "\n").splitlines() if term.strip()
        )
    )
    if not terms:
        return None
    _ = target.write_text("\n".join(terms) + "\n", encoding="utf-8")
    return target


def _run_qwen_asr(
    toolchain: Toolchain,
    chunk_wav_path: Path,
    hotword_path: Path | None,
) -> str:
    arguments = [
        toolchain.engine,
        "-d",
        toolchain.model,
        "-i",
        chunk_wav_path,
        "-S",
        "30",
        "--language",
        "Chinese",
        "--silent",
        "--repetition-penalty",
        "1.2",
        "--repetition-window",
        "200",
    ]
    if hotword_path is not None:
        arguments.extend(("--hotword-bias", hotword_path))
    result = subprocess.run(
        arguments,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def run_transcription(  # noqa: C901, PLR0912, PLR0915
    config: TranscriptionConfig,
) -> TranscriptionResult:
    if config.voiceprint_model_path is not None and not config.voiceprint_model_path.is_file():
        message = f"{VOICEPRINT_MODEL_ERROR}: {config.voiceprint_model_path}"
        raise RuntimeError(message)
    diarization_config = (
        DiarizationConfig.from_model_dir(
            config.diarization_model_dir,
            num_clusters=config.diarization_num_clusters,
        )
        if config.diarization_model_dir is not None
        else None
    )
    diarization_turns: tuple[DiarizationTurn, ...] = ()
    with TemporaryDirectory(prefix="meeting-transcriber-") as temporary_directory:
        if config.toolchain.asr_backend == "qwen":
            qwen_model_path = Path(config.toolchain.model)
            if not config.toolchain.engine.is_file():
                message = f"Qwen ASR runtime does not exist: {config.toolchain.engine}"
                raise RuntimeError(message)
            if not qwen_model_path.is_dir():
                message = f"Qwen ASR model directory does not exist: {qwen_model_path}"
                raise RuntimeError(message)
            qwen_hotword_path = _write_qwen_hotwords(
                config.hotwords,
                Path(temporary_directory) / "hotwords.txt",
            )
        else:
            qwen_hotword_path = None
        diarization_wav_path: Path | None = None
        if diarization_config is not None and config.toolchain.asr_backend == "vibevoice":
            preflight_diarization(diarization_config)
        wav_path = Path(temporary_directory) / "input.wav"
        _report_progress(config, 5, "准备音频")
        _ = subprocess.run(
            [
                config.toolchain.ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                config.input_path,
                "-ac",
                "1",
                "-ar",
                "16000" if config.toolchain.asr_backend == "qwen" else "24000",
                "-c:a",
                "pcm_s16le",
                wav_path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        if diarization_config is not None and config.toolchain.asr_backend == "vibevoice":
            diarization_wav_path = Path(temporary_directory) / "diarization.wav"
            _ = subprocess.run(
                [
                    config.toolchain.ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    config.input_path,
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    diarization_wav_path,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            try:
                diarization_turns = run_diarization(diarization_wav_path, diarization_config)
            except RuntimeError as error:
                raise DiarizationConfigurationError(
                    diarization_config.segmentation_model.parent.parent,
                    str(error),
                ) from error
        duration_seconds = _probe_duration(config.toolchain.ffprobe, wav_path)
        _report_progress(config, 15, "开始转录")
        chunk_count = max(1, math.ceil(duration_seconds / CHUNK_SECONDS))
        all_segments: list[Segment] = []
        qwen_chunks: list[QwenChunk] = []
        chunk_dir = config.output_path.parent / f"{config.output_path.stem}.chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        for chunk_index in range(chunk_count):
            chunk_start = chunk_index * CHUNK_SECONDS
            chunk_wav_path = Path(temporary_directory) / f"chunk-{chunk_index}.wav"
            chunk_output_path = chunk_dir / f"chunk-{chunk_index}"
            _ = subprocess.run(
                [
                    config.toolchain.ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-ss",
                    str(chunk_start),
                    "-t",
                    str(CHUNK_SECONDS),
                    "-i",
                    wav_path,
                    "-c:a",
                    "pcm_s16le",
                    chunk_wav_path,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            match config.toolchain.asr_backend:
                case "vibevoice":
                    _ = subprocess.run(
                        [
                            config.toolchain.engine,
                            "-m",
                            "mlx_audio.stt.generate",
                            "--model",
                            config.toolchain.model,
                            "--audio",
                            chunk_wav_path,
                            "--output-path",
                            chunk_output_path,
                            "--format",
                            "json",
                            "--max-tokens",
                            str(ENGINE_MAX_TOKENS),
                            "--context",
                            _engine_context(config.hotwords),
                            "--gen-kwargs",
                            ENGINE_GEN_KWARGS,
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    raw_output = chunk_output_path.with_suffix(".json").read_text(encoding="utf-8")
                    chunk_segments = parse_mlx_json(raw_output, allow_empty=True)
                case "qwen":
                    qwen_text = _run_qwen_asr(
                        config.toolchain,
                        chunk_wav_path,
                        qwen_hotword_path,
                    )
                    chunk_segments = parse_qwen_text(
                        qwen_text,
                        0.0,
                        min(CHUNK_SECONDS, duration_seconds - chunk_start),
                        allow_empty=True,
                    )
                    qwen_chunks.append(
                        QwenChunk(
                            start_seconds=chunk_start,
                            end_seconds=min(duration_seconds, chunk_start + CHUNK_SECONDS),
                            wav_path=chunk_wav_path,
                            text=chunk_segments[0].content if chunk_segments else "",
                        )
                    )
                    if config.toolchain.forced_aligner_model is not None:
                        chunk_segments = ()
                case unreachable:
                    assert_never(unreachable)
            all_segments.extend(
                Segment(
                    start_seconds=segment.start_seconds + chunk_start,
                    end_seconds=segment.end_seconds + chunk_start,
                    speaker=segment.speaker,
                    content=segment.content,
                )
                for segment in chunk_segments
            )
            asr_progress_end = (
                65
                if config.toolchain.asr_backend == "qwen"
                and config.toolchain.forced_aligner_model is not None
                else 85
            )
            percent = 15 + math.floor((asr_progress_end - 15) * (chunk_index + 1) / chunk_count)
            _report_progress(
                config,
                percent,
                "Qwen ASR 转录中" if config.toolchain.asr_backend == "qwen" else "转录中",
            )
        use_forced_aligner = (
            config.toolchain.asr_backend == "qwen"
            and config.toolchain.forced_aligner_model is not None
        )
        if use_forced_aligner:
            forced_aligner_model = config.toolchain.forced_aligner_model
            if forced_aligner_model is None:
                message = "Qwen ForcedAligner model is not configured"
                raise RuntimeError(message)
            if not forced_aligner_model.is_dir():
                message = (
                    f"Qwen ForcedAligner model directory does not exist: {forced_aligner_model}"
                )
                raise RuntimeError(message)
            _report_progress(
                config,
                68,
                "Qwen ASR 已退出\N{FULLWIDTH COMMA}开始 ForcedAligner 时间对齐",
            )
            for chunk_index, chunk in enumerate(qwen_chunks):
                if chunk.text:
                    alignment_output_path = Path(temporary_directory) / f"alignment-{chunk_index}"
                    alignment = run_forced_alignment(
                        Path(sys.executable),
                        forced_aligner_model,
                        chunk.wav_path,
                        chunk.text,
                        alignment_output_path,
                    )
                    all_segments.extend(
                        aligned_tokens_to_segments(
                            alignment,
                            chunk.text,
                            chunk.start_seconds,
                            chunk.end_seconds - chunk.start_seconds,
                        )
                    )
                percent = 68 + math.floor(16 * (chunk_index + 1) / max(1, len(qwen_chunks)))
                _report_progress(config, percent, "ForcedAligner 对齐中")
            _report_progress(
                config,
                85,
                "ForcedAligner 已退出\N{FULLWIDTH COMMA}开始 3D-Speaker",
            )
        if not all_segments:
            raise EngineOutputError(ERROR_NO_SEGMENTS)
        segments = tuple(all_segments)
        diagnostics = AssignmentDiagnostics(assigned_segments=0, fallback_segments=0)
        speaker_wav_path = diarization_wav_path or wav_path
        if diarization_config is not None and diarization_wav_path is None:
            preflight_diarization(diarization_config)
            try:
                diarization_turns = run_diarization(speaker_wav_path, diarization_config)
            except RuntimeError as error:
                raise DiarizationConfigurationError(
                    diarization_config.segmentation_model.parent.parent,
                    str(error),
                ) from error
        elif (
            diarization_config is None
            and config.voiceprint_model_path is not None
            and config.speaker_profiles_path is not None
            and config.toolchain.asr_backend != "qwen"
        ):
            speaker_wav_path = Path(temporary_directory) / "diarization.wav"
            _ = subprocess.run(
                [
                    config.toolchain.ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    config.input_path,
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    speaker_wav_path,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        if diarization_config is not None:
            segments, diagnostics = reconcile_segments(segments, diarization_turns)
        speaker_embeddings: tuple[SpeakerEmbedding, ...] = ()
        if config.voiceprint_model_path is not None and config.speaker_profiles_path is not None:
            _report_progress(config, 90, "3D-Speaker 声纹匹配")
            speaker_embeddings = extract_speaker_embeddings(
                speaker_wav_path,
                segments,
                config.voiceprint_model_path,
            )
            profiles = SpeakerProfileStore.load(config.speaker_profiles_path)
            segments = apply_saved_speaker_labels(segments, speaker_embeddings, profiles)
    rendered = format_transcript(segments)
    speaker_summary = summarize_speakers(segments)
    quality_warning = speaker_quality_warning(speaker_summary)
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    _ = config.output_path.write_text(rendered, encoding="utf-8")
    _report_progress(config, 95, "写入结果")

    comparison: Comparison | None = None
    report_path: Path | None = None
    if config.reference_path is not None:
        reference = config.reference_path.read_text(encoding="utf-8")
        comparison = compare_transcripts(rendered, reference)
        report_path = config.output_path.with_name(config.output_path.stem + "_对比报告.txt")
        report_lines = [
            f"独立说话人分离: {'已启用' if diarization_config is not None else '未启用'}",
            f"分离标签已分配段落数: {diagnostics.assigned_segments}",
            f"沿用原标签段落数: {diagnostics.fallback_segments}",
            f"生成说话人数: {comparison.generated_speakers}",
            f"参考说话人数: {comparison.reference_speakers}",
            f"生成段落数: {comparison.generated_segments}",
            f"参考段落数: {comparison.reference_segments}",
            f"生成字符数: {comparison.generated_characters}",
            f"参考字符数: {comparison.reference_characters}",
            f"字符编辑距离: {comparison.edit_distance}",
            f"字符相似度: {comparison.similarity:.2%}",
            "说话人段落分布: "
            + "、".join(
                f"SPEAKER_{speaker:02d}={count}" for speaker, count in speaker_summary.distribution
            ),
            f"说话人切换次数: {speaker_summary.turns}",
            f"主说话人段落占比: {speaker_summary.dominant_ratio:.2%}",
        ]
        if diarization_config is not None:
            report_lines.append(
                "说话人分布说明: 以下为本次独立分离运行的描述性统计"
                + chr(0xFF0C)
                + "不代表说话人识别准确率提升。"
            )
        if quality_warning is not None:
            report_lines.append(f"质量提示: {quality_warning}")
        _ = report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return TranscriptionResult(
        output_path=config.output_path,
        report_path=report_path,
        segments=len(segments),
        speakers=len({segment.speaker for segment in segments}),
        speaker_summary=speaker_summary,
        quality_warning=quality_warning,
        comparison=comparison,
        diarization_enabled=diarization_config is not None,
        diarization_assigned_segments=diagnostics.assigned_segments,
        diarization_fallback_segments=diagnostics.fallback_segments,
        segments_data=segments,
        speaker_embeddings=speaker_embeddings,
    )
