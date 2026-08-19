from pathlib import Path

import pytest

from meeting_transcriber import pipeline
from meeting_transcriber.diarization import DiarizationTurn
from meeting_transcriber.diarization_config import (
    EMBEDDING_MODEL_RELATIVE_PATH,
    SEGMENTATION_MODEL_RELATIVE_PATH,
    DiarizationConfig,
    DiarizationConfigurationError,
)
from meeting_transcriber.forced_alignment import ForcedAlignment
from meeting_transcriber.pipeline import Toolchain, TranscriptionConfig, run_transcription
from meeting_transcriber.speaker_profiles import SpeakerProfileStore
from meeting_transcriber.transcript import EngineOutputError, Segment, parse_mlx_json
from meeting_transcriber.voiceprints import SpeakerEmbedding


def _make_executable(path: Path, source: str) -> Path:
    _ = path.write_text(source, encoding="utf-8")
    path.chmod(0o755)
    return path


def _write_model_artifacts(model_dir: Path) -> None:
    segmentation_model = model_dir / SEGMENTATION_MODEL_RELATIVE_PATH
    segmentation_model.parent.mkdir(parents=True)
    _ = segmentation_model.write_bytes(b"segmentation")
    _ = (model_dir / EMBEDDING_MODEL_RELATIVE_PATH).write_bytes(b"embedding")


def _make_toolchain(
    tmp_path: Path,
    segments_json: str,
    duration_seconds: float = 8.0,
) -> Toolchain:
    ffmpeg = _make_executable(
        tmp_path / "ffmpeg",
        "\n".join(
            (
                "#!/bin/sh",
                f"printf '%s\\n' \"$*\" >> '{tmp_path / 'ffmpeg-arguments.txt'}'",
                "input=''",
                'for arg in "$@"; do',
                '  if [ "$previous" = \'-i\' ]; then input="$arg"; fi',
                '  previous="$arg"',
                '  output="$arg"',
                "done",
                'cp "$input" "$output"',
                "",
            )
        ),
    )
    ffprobe = _make_executable(
        tmp_path / "ffprobe",
        "\n".join(
            (
                "#!/bin/sh",
                f"echo 'duration={duration_seconds:.1f}'",
                "",
            )
        ),
    )
    engine = _make_executable(
        tmp_path / "python",
        "\n".join(
            (
                "#!/bin/sh",
                f"printf '%s\\n' \"$*\" >> '{tmp_path / 'engine-arguments.txt'}'",
                "output=''",
                'for arg in "$@"; do',
                '  if [ "$previous" = \'--output-path\' ]; then output="$arg"; fi',
                '  previous="$arg"',
                "done",
                f"printf '%s' '{segments_json}' > $output.json",
                "",
            )
        ),
    )
    return Toolchain(ffmpeg=ffmpeg, ffprobe=ffprobe, engine=engine, model="local-test-model")


def _no_diarization(_wav_path: Path, _config: DiarizationConfig) -> tuple[DiarizationTurn, ...]:
    return ()


def test_run_transcription_when_m4a_and_reference_are_supplied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    input_path = tmp_path / "meeting.m4a"
    _ = input_path.write_bytes(b"fake audio")
    output_path = tmp_path / "meeting.txt"
    reference_path = tmp_path / "reference.txt"
    _ = reference_path.write_text(
        "SPEAKER_01 0:00:00\n大家好。\nSPEAKER_00 0:00:05\n开始吧。\n",
        encoding="utf-8",
    )
    toolchain = _make_toolchain(
        tmp_path,
        (
            '{"segments":['
            '{"text":"大家好。","start":0.0,"end":5.25,"speaker_id":1},'
            '{"text":"开始吧。","start":5.25,"end":8.0,"speaker_id":0}'
            "]}"
        ),
    )
    adapter_calls: list[Path] = []

    def fake_run_diarization(
        wav_path: Path,
        _config: DiarizationConfig,
    ) -> tuple[DiarizationTurn, ...]:
        adapter_calls.append(wav_path)
        return ()

    monkeypatch.setattr(
        "meeting_transcriber.pipeline.run_diarization",
        fake_run_diarization,
    )
    progress_events: list[tuple[int, str]] = []

    def progress_callback(percent: int, stage: str) -> None:
        progress_events.append((percent, stage))

    config = TranscriptionConfig(
        input_path=input_path,
        output_path=output_path,
        reference_path=reference_path,
        toolchain=toolchain,
        hotwords="AGV\nEAP\n派工",
        progress_callback=progress_callback,
    )

    # When
    result = run_transcription(config)

    # Then
    assert result.output_path.read_text(encoding="utf-8") == reference_path.read_text(
        encoding="utf-8"
    )
    assert result.segments == 2
    assert result.comparison is not None
    assert result.comparison.similarity == 1.0
    assert result.speaker_summary.distribution == ((0, 1), (1, 1))
    assert result.speaker_summary.turns == 1
    assert result.report_path is not None
    report = result.report_path.read_text(encoding="utf-8")
    assert "说话人段落分布: SPEAKER_00=1、SPEAKER_01=1" in report
    assert "说话人切换次数: 1" in report
    assert result.diarization_enabled is False
    assert result.diarization_assigned_segments == 0
    assert result.diarization_fallback_segments == 0
    assert progress_events[0] == (5, "准备音频")
    assert progress_events[-1] == (95, "写入结果")
    assert adapter_calls == []
    ffmpeg_arguments = (tmp_path / "ffmpeg-arguments.txt").read_text(encoding="utf-8")
    assert "-ar 24000" in ffmpeg_arguments
    assert "-ar 16000" not in ffmpeg_arguments
    engine_arguments = (tmp_path / "engine-arguments.txt").read_text(encoding="utf-8")
    assert engine_arguments.startswith(
        "-m mlx_audio.stt.generate --model local-test-model --audio "
    )
    assert " --format json --max-tokens 8192 --context " in engine_arguments
    assert "AGV、EAP、派工" in engine_arguments
    assert engine_arguments.endswith(
        '--gen-kwargs {"temperature":0.0,"repetition_penalty":1.1,"repetition_context_size":100}\n'
    )


def test_engine_context_compacts_and_deduplicates_hotwords() -> None:
    # Given
    hotwords = " AGV\nEAP\nAGV,派工 "

    # When
    context = pipeline._engine_context(hotwords)

    # Then
    assert context.startswith(pipeline.DEFAULT_CONTEXT)
    assert context.endswith("AGV、EAP、派工")
    assert context.count("AGV") == 1


def test_qwen_backend_does_not_drop_weak_speech_as_silence(
    tmp_path: Path,
) -> None:
    # Given
    input_path = tmp_path / "meeting.m4a"
    _ = input_path.write_bytes(b"fake audio")
    output_path = tmp_path / "meeting.txt"
    qwen_model = tmp_path / "qwen-model"
    qwen_model.mkdir()
    qwen = _make_executable(
        tmp_path / "qwen_asr",
        "\n".join(
            (
                "#!/bin/sh",
                f"printf '%s\\n' \"$*\" >> '{tmp_path / 'qwen-arguments.txt'}'",
                "printf 'Qwen识别结果。\\n'",
                "",
            )
        ),
    )
    base_toolchain = _make_toolchain(tmp_path, '{"segments":[]}')
    toolchain = Toolchain(
        ffmpeg=base_toolchain.ffmpeg,
        ffprobe=base_toolchain.ffprobe,
        engine=qwen,
        model=str(qwen_model),
        asr_backend="qwen",
    )
    config = TranscriptionConfig(
        input_path=input_path,
        output_path=output_path,
        reference_path=None,
        toolchain=toolchain,
        hotwords="AGV\nEAP",
    )

    # When
    result = run_transcription(config)

    # Then
    assert result.segments_data == (Segment(0.0, 8.0, 0, "Qwen识别结果。"),)
    assert output_path.read_text(encoding="utf-8") == ("SPEAKER_00 0:00:00\nQwen识别结果。\n")
    qwen_arguments = (tmp_path / "qwen-arguments.txt").read_text(encoding="utf-8")
    assert f"-d {qwen_model}" in qwen_arguments
    assert "-S 30 --language Chinese --silent" in qwen_arguments
    assert "--skip-silence" not in qwen_arguments
    assert "--repetition-penalty 1.2 --repetition-window 200" in qwen_arguments
    assert "--prompt" not in qwen_arguments
    ffmpeg_arguments = (tmp_path / "ffmpeg-arguments.txt").read_text(encoding="utf-8")
    assert "-ar 16000" in ffmpeg_arguments


def test_run_transcription_stages_qwen_alignment_after_all_asr_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "meeting.m4a"
    _ = input_path.write_bytes(b"fake audio")
    output_path = tmp_path / "meeting.txt"
    qwen_model = tmp_path / "qwen-model"
    qwen_model.mkdir()
    forced_aligner_model = tmp_path / "forced-aligner"
    forced_aligner_model.mkdir()
    qwen = _make_executable(
        tmp_path / "qwen_asr",
        "\n".join(
            (
                "#!/bin/sh",
                f"printf '%s\\n' asr >> '{tmp_path / 'qwen-arguments.txt'}'",
                "printf '你好。\\n'",
                "",
            )
        ),
    )
    base_toolchain = _make_toolchain(tmp_path, '{"segments":[]}', duration_seconds=360.0)
    toolchain = Toolchain(
        ffmpeg=base_toolchain.ffmpeg,
        ffprobe=base_toolchain.ffprobe,
        engine=qwen,
        model=str(qwen_model),
        asr_backend="qwen",
        forced_aligner_model=forced_aligner_model,
    )
    alignment_calls: list[tuple[int, str]] = []

    def fake_run_forced_alignment(
        _python_executable: Path,
        _model_path: Path,
        _audio_path: Path,
        text: str,
        _output_path: Path,
    ) -> tuple[ForcedAlignment, ...]:
        asr_calls = (tmp_path / "qwen-arguments.txt").read_text(encoding="utf-8").splitlines()
        alignment_calls.append((len(asr_calls), text))
        return (
            ForcedAlignment("你", 0.0, 0.08),
            ForcedAlignment("好", 0.08, 0.16),
        )

    monkeypatch.setattr(pipeline, "run_forced_alignment", fake_run_forced_alignment)

    result = run_transcription(
        TranscriptionConfig(
            input_path=input_path,
            output_path=output_path,
            reference_path=None,
            toolchain=toolchain,
        )
    )

    assert alignment_calls == [(2, "你好。"), (2, "你好。")]
    assert result.segments_data == (
        Segment(0.0, 0.16, 0, "你好。"),
        Segment(180.0, 180.16, 0, "你好。"),
    )


def test_run_transcription_when_diarization_is_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    input_path, output_path = tmp_path / "meeting.m4a", tmp_path / "meeting.txt"
    _ = input_path.write_bytes(b"fake audio")
    reference_path = tmp_path / "reference.txt"
    _ = reference_path.write_text(
        "SPEAKER_04 0:00:00\n大家好。\nSPEAKER_00 0:00:05\n开始吧。\n",
        encoding="utf-8",
    )
    model_dir = tmp_path / "models"
    _write_model_artifacts(model_dir)
    toolchain = _make_toolchain(
        tmp_path,
        (
            '{"segments":['
            '{"text":"大家好。","start":0.0,"end":5.25,"speaker_id":1},'
            '{"text":"开始吧。","start":5.25,"end":8.0,"speaker_id":0}'
            "]}"
        ),
    )
    adapter_calls: list[Path] = []

    def fake_run_diarization(
        wav_path: Path,
        _config: DiarizationConfig,
    ) -> tuple[DiarizationTurn, ...]:
        adapter_calls.append(wav_path)
        return (DiarizationTurn(start_seconds=0.0, end_seconds=5.25, speaker=4),)

    monkeypatch.setattr(
        "meeting_transcriber.pipeline.run_diarization",
        fake_run_diarization,
    )

    def fake_preflight(_config: DiarizationConfig) -> None:
        return None

    monkeypatch.setattr("meeting_transcriber.pipeline.preflight_diarization", fake_preflight)
    config = TranscriptionConfig(
        input_path=input_path,
        output_path=output_path,
        reference_path=reference_path,
        toolchain=toolchain,
        diarization_model_dir=model_dir,
    )

    # When
    result = run_transcription(config)

    # Then
    assert output_path.read_text(encoding="utf-8") == reference_path.read_text(encoding="utf-8")
    assert len(adapter_calls) == 1
    assert adapter_calls[0].name == "diarization.wav"
    ffmpeg_invocations = (
        (tmp_path / "ffmpeg-arguments.txt").read_text(encoding="utf-8").splitlines()
    )
    assert len(ffmpeg_invocations) == 3
    assert "-ar 24000" in ffmpeg_invocations[0]
    assert "-ar 16000" in ffmpeg_invocations[1]
    assert result.diarization_enabled is True
    assert result.diarization_assigned_segments == 1
    assert result.diarization_fallback_segments == 1
    assert result.speaker_summary.distribution == ((0, 1), (4, 1))
    assert result.report_path is not None
    report = result.report_path.read_text(encoding="utf-8")
    assert "独立说话人分离: 已启用" in report
    assert report.count("说话人分布说明: 以下为本次独立分离运行的描述性统计" + chr(0xFF0C) + "不代表说话人识别准确率提升。") == 1  # fmt: skip  # noqa: E501
    assert "分离标签已分配段落数: 1" in report
    assert "沿用原标签段落数: 1" in report
    assert "说话人段落分布: SPEAKER_00=1、SPEAKER_04=1" in report


@pytest.mark.parametrize("artifact_state", ["missing", "empty", "not_directory", "corrupt"])
def test_run_transcription_when_diarization_artifacts_are_invalid_is_atomic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact_state: str,
) -> None:
    # Given
    input_path = tmp_path / "meeting.m4a"
    _ = input_path.write_bytes(b"fake audio")
    output_path = tmp_path / "existing" / "meeting.txt"
    output_path.parent.mkdir()
    _ = output_path.write_bytes(b"sentinel-output")
    report_path = output_path.with_name("meeting_对比报告.txt")
    _ = report_path.write_bytes(b"sentinel-report")
    model_dir = tmp_path / "models"
    corrupt_path = model_dir / SEGMENTATION_MODEL_RELATIVE_PATH
    toolchain = Toolchain(
        ffmpeg=tmp_path / "must-not-run-ffmpeg",
        ffprobe=tmp_path / "must-not-run-ffprobe",
        engine=tmp_path / "must-not-run-engine",
        model="local-test-model",
    )
    if artifact_state == "not_directory":
        _ = model_dir.write_bytes(b"not a directory")
    elif artifact_state == "corrupt":
        _write_model_artifacts(model_dir)
        toolchain = _make_toolchain(tmp_path, '{"segments":[]}')

        def fail_preflight(_config: DiarizationConfig) -> None:
            raise DiarizationConfigurationError(corrupt_path, "Protobuf parsing failed")

        monkeypatch.setattr("meeting_transcriber.pipeline.preflight_diarization", fail_preflight)
    else:
        segmentation_model = model_dir / SEGMENTATION_MODEL_RELATIVE_PATH
        segmentation_model.parent.mkdir(parents=True)
        if artifact_state == "empty":
            _ = segmentation_model.write_bytes(b"")
        _ = (model_dir / EMBEDDING_MODEL_RELATIVE_PATH).write_bytes(b"embedding")
    config = TranscriptionConfig(
        input_path=input_path,
        output_path=output_path,
        reference_path=tmp_path / "reference.txt",
        toolchain=toolchain,
        diarization_model_dir=model_dir,
    )

    # When / Then
    with pytest.raises(DiarizationConfigurationError) as error_info:
        _ = run_transcription(config)
    if artifact_state == "corrupt":
        assert str(corrupt_path) in str(error_info.value)
    assert output_path.read_bytes() == b"sentinel-output"
    assert report_path.read_bytes() == b"sentinel-report"
    assert not (tmp_path / "ffmpeg-arguments.txt").exists()


def test_run_transcription_when_missing_model_and_output_parent_are_absent_is_atomic(
    tmp_path: Path,
) -> None:
    # Given
    output_path = tmp_path / "absent" / "meeting.txt"
    config = TranscriptionConfig(
        input_path=tmp_path / "meeting.m4a",
        output_path=output_path,
        reference_path=None,
        toolchain=Toolchain(
            ffmpeg=tmp_path / "must-not-run-ffmpeg",
            ffprobe=tmp_path / "must-not-run-ffprobe",
            engine=tmp_path / "must-not-run-engine",
            model="local-test-model",
        ),
        diarization_model_dir=tmp_path / "missing-models",
    )

    # When / Then
    with pytest.raises(DiarizationConfigurationError):
        _ = run_transcription(config)
    assert not output_path.parent.exists()


def test_run_transcription_when_audio_spans_multiple_chunks_shifts_timestamps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: 720s audio -> 4 chunks of 180s, each chunk emits the same segments.
    input_path = tmp_path / "meeting.m4a"
    _ = input_path.write_bytes(b"fake audio")
    output_path = tmp_path / "meeting.txt"
    toolchain = _make_toolchain(
        tmp_path,
        (
            '{"segments":['
            '{"text":"大家好。","start":0.0,"end":5.25,"speaker_id":1},'
            '{"text":"开始吧。","start":5.25,"end":8.0,"speaker_id":0}'
            "]}"
        ),
        duration_seconds=720.0,
    )
    monkeypatch.setattr(
        "meeting_transcriber.pipeline.run_diarization",
        _no_diarization,
    )
    config = TranscriptionConfig(
        input_path=input_path,
        output_path=output_path,
        reference_path=None,
        toolchain=toolchain,
    )

    # When
    result = run_transcription(config)

    # Then: four engine invocations, chunk N shifted by N*180s.
    engine_lines = (tmp_path / "engine-arguments.txt").read_text(encoding="utf-8").splitlines()
    assert len(engine_lines) == 4
    assert "--audio" in engine_lines[0]
    assert "chunk-0.wav" in engine_lines[0]
    assert "chunk-3.wav" in engine_lines[3]
    rendered = output_path.read_text(encoding="utf-8")
    assert "SPEAKER_01 0:00:00\n大家好。" in rendered
    assert "SPEAKER_00 0:00:05\n开始吧。" in rendered
    assert "SPEAKER_01 0:03:00\n大家好。" in rendered
    assert "SPEAKER_00 0:03:05\n开始吧。" in rendered
    assert "SPEAKER_01 0:06:00\n大家好。" in rendered
    assert "SPEAKER_00 0:06:05\n开始吧。" in rendered
    assert "SPEAKER_01 0:09:00\n大家好。" in rendered
    assert "SPEAKER_00 0:09:05\n开始吧。" in rendered
    assert result.segments == 8
    assert result.speaker_summary.distribution == ((0, 4), (1, 4))
    ffmpeg_lines = (tmp_path / "ffmpeg-arguments.txt").read_text(encoding="utf-8").splitlines()
    assert len(ffmpeg_lines) == 5


def test_run_transcription_when_one_chunk_has_no_speaker_segments_skips_that_chunk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = tmp_path / "meeting.m4a"
    _ = input_path.write_bytes(b"fake audio")
    output_path = tmp_path / "meeting.txt"
    toolchain = _make_toolchain(
        tmp_path,
        '{"segments":[{"text":"大家好。","start":0.0,"end":5.25,"speaker_id":1}]}',
        duration_seconds=720.0,
    )
    real_parse = parse_mlx_json
    calls = 0

    def parse_with_empty_chunk(raw: str, *, allow_empty: bool = False) -> tuple[Segment, ...]:
        nonlocal calls
        calls += 1
        if calls == 2:
            assert allow_empty
            return ()
        return real_parse(raw, allow_empty=allow_empty)

    monkeypatch.setattr(pipeline, "parse_mlx_json", parse_with_empty_chunk)
    config = TranscriptionConfig(
        input_path=input_path,
        output_path=output_path,
        reference_path=None,
        toolchain=toolchain,
    )

    result = run_transcription(config)

    assert result.segments == 3
    assert output_path.read_text(encoding="utf-8").count("大家好。") == 3


def test_run_transcription_when_voiceprint_profile_matches_renames_speaker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    input_path = tmp_path / "meeting.m4a"
    _ = input_path.write_bytes(b"fake audio")
    output_path = tmp_path / "meeting.txt"
    model_path = tmp_path / "speaker-embedding.onnx"
    _ = model_path.write_bytes(b"model")
    profiles_path = tmp_path / "speaker-profiles.json"
    profiles = SpeakerProfileStore.load(profiles_path)
    profiles.register("主持人", (1.0, 0.0))
    profiles.save()
    toolchain = _make_toolchain(
        tmp_path,
        '{"segments":[{"text":"大家好。","start":0.0,"end":5.25,"speaker_id":1}]}',
    )
    wav_existed_during_extraction: list[bool] = []

    def fake_extract(
        wav_path: Path,
        _segments: tuple[Segment, ...],
        _model_path: Path,
    ) -> tuple[SpeakerEmbedding, ...]:
        wav_existed_during_extraction.append(wav_path.is_file())
        return (SpeakerEmbedding(speaker=1, vector=(1.0, 0.0)),)

    monkeypatch.setattr(pipeline, "extract_speaker_embeddings", fake_extract)
    config = TranscriptionConfig(
        input_path=input_path,
        output_path=output_path,
        reference_path=None,
        toolchain=toolchain,
        voiceprint_model_path=model_path,
        speaker_profiles_path=profiles_path,
    )

    # When
    result = run_transcription(config)

    # Then
    assert output_path.read_text(encoding="utf-8") == "主持人 0:00:00\n大家好。\n"
    assert wav_existed_during_extraction == [True]
    assert result.speaker_embeddings == (SpeakerEmbedding(speaker=1, vector=(1.0, 0.0)),)


def test_run_transcription_when_all_chunks_are_empty_raises_engine_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: 720s audio, engine returns empty segments for every chunk.
    input_path = tmp_path / "meeting.m4a"
    _ = input_path.write_bytes(b"fake audio")
    output_path = tmp_path / "meeting.txt"
    toolchain = _make_toolchain(
        tmp_path,
        '{"segments":[]}',
        duration_seconds=720.0,
    )
    monkeypatch.setattr(
        "meeting_transcriber.pipeline.run_diarization",
        _no_diarization,
    )
    config = TranscriptionConfig(
        input_path=input_path,
        output_path=output_path,
        reference_path=None,
        toolchain=toolchain,
    )

    # When / Then
    with pytest.raises(EngineOutputError, match="did not return speaker segments"):
        _ = run_transcription(config)
    assert not output_path.exists()
