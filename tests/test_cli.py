import os
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from meeting_transcriber.cli import app
from meeting_transcriber.diarization import DiarizationTurn
from meeting_transcriber.diarization_config import (
    EMBEDDING_MODEL_RELATIVE_PATH,
    SEGMENTATION_MODEL_RELATIVE_PATH,
    DiarizationConfig,
    DiarizationConfigurationError,
)


def _write_executable(path: Path, lines: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)


def _write_model_artifacts(model_dir: Path) -> None:
    segmentation_model = model_dir / SEGMENTATION_MODEL_RELATIVE_PATH
    segmentation_model.parent.mkdir(parents=True)
    _ = segmentation_model.write_bytes(b"segmentation")
    _ = (model_dir / EMBEDDING_MODEL_RELATIVE_PATH).write_bytes(b"embedding")


def _install_fake_toolchain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fake_bin = tmp_path / "bin"
    _write_executable(
        fake_bin / "ffmpeg",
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
        ),
    )
    fake_python = tmp_path / "python"
    _write_executable(
        fake_python,
        (
            "#!/bin/sh",
            f"printf '%s\\n' \"$*\" > '{tmp_path / 'engine-arguments.txt'}'",
            "output=''",
            'for arg in "$@"; do',
            '  if [ "$previous" = \'--output-path\' ]; then output="$arg"; fi',
            '  previous="$arg"',
            "done",
            "cat > \"$output.json\" <<'EOF'",
            '{"segments":[{"text":"大家好。","start":0.0,"end":5.25,"speaker_id":1}]}',
            "EOF",
        ),
    )
    _write_executable(
        fake_bin / "ffprobe",
        (
            "#!/bin/sh",
            "echo 'duration=8.0'",
        ),
    )
    monkeypatch.setenv("PATH", str(fake_bin) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(sys, "executable", str(fake_python))
    return fake_python


def test_cli_when_m4a_output_and_reference_are_provided(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    input_path = tmp_path / "meeting.m4a"
    _ = input_path.write_bytes(b"fake audio")
    output_path = tmp_path / "meeting.txt"
    reference_path = tmp_path / "reference.txt"
    expected = "SPEAKER_01 0:00:00\n大家好。\n"
    _ = reference_path.write_text(expected, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    _ = _install_fake_toolchain(tmp_path, monkeypatch)

    # When
    result = CliRunner().invoke(
        app,
        [str(input_path), "--output", str(output_path), "--reference", str(reference_path)],
    )

    # Then
    assert result.exit_code == 0
    assert output_path.read_text(encoding="utf-8") == expected
    assert output_path.with_name("meeting_对比报告.txt").exists()
    assert "独立说话人分离: 未启用" in result.stdout
    assert "分离标签已分配段落数: 0" in result.stdout
    assert "沿用原标签段落数: 0" in result.stdout
    ffmpeg_arguments = (tmp_path / "ffmpeg-arguments.txt").read_text(encoding="utf-8")
    assert "-ar 24000" in ffmpeg_arguments
    assert "-ar 16000" not in ffmpeg_arguments
    engine_arguments = (tmp_path / "engine-arguments.txt").read_text(encoding="utf-8")
    assert engine_arguments.startswith(
        "-m mlx_audio.stt.generate --model mlx-community/VibeVoice-ASR-4bit --audio "
    )
    assert engine_arguments.endswith(
        '--gen-kwargs {"temperature":0.0,"repetition_penalty":1.1,"repetition_context_size":100}\n'
    )


def test_cli_when_output_is_omitted_and_hotwords_file_is_provided(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    input_path = tmp_path / "项目会议.m4a"
    _ = input_path.write_bytes(b"fake audio")
    hotwords_path = tmp_path / "hotwords.txt"
    _ = hotwords_path.write_text("AGV\nEAP\n派工\n", encoding="utf-8")
    monkeypatch.setattr("meeting_transcriber.cli.DEFAULT_HOTWORDS_PATH", hotwords_path)
    _ = _install_fake_toolchain(tmp_path, monkeypatch)

    # When
    result = CliRunner().invoke(
        app,
        [str(input_path)],
    )

    # Then
    output_path = tmp_path / "项目会议转录.txt"
    assert result.exit_code == 0
    assert output_path.exists()
    engine_arguments = (tmp_path / "engine-arguments.txt").read_text(encoding="utf-8")
    assert "AGV、EAP、派工" in engine_arguments


def test_cli_when_diarization_is_enabled_without_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    input_path = tmp_path / "meeting.m4a"
    _ = input_path.write_bytes(b"fake audio")
    output_path = tmp_path / "meeting.txt"
    model_dir = tmp_path / "models"
    _write_model_artifacts(model_dir)
    _ = _install_fake_toolchain(tmp_path, monkeypatch)

    def fake_run_diarization(
        wav_path: Path,
        _config: DiarizationConfig,
    ) -> tuple[DiarizationTurn, ...]:
        assert wav_path.name == "diarization.wav"
        return (DiarizationTurn(start_seconds=0.0, end_seconds=5.25, speaker=7),)

    monkeypatch.setattr(
        "meeting_transcriber.pipeline.run_diarization",
        fake_run_diarization,
    )

    def fake_preflight(_config: DiarizationConfig) -> None:
        return None

    monkeypatch.setattr("meeting_transcriber.pipeline.preflight_diarization", fake_preflight)

    # When
    result = CliRunner().invoke(
        app,
        [
            str(input_path),
            "--output",
            str(output_path),
            "--diarization-model-dir",
            str(model_dir),
        ],
    )

    # Then
    assert result.exit_code == 0
    assert output_path.read_text(encoding="utf-8") == "SPEAKER_07 0:00:00\n大家好。\n"
    assert "独立说话人分离: 已启用" in result.stdout
    assert "分离标签已分配段落数: 1" in result.stdout
    assert "沿用原标签段落数: 0" in result.stdout
    assert "说话人段落分布: SPEAKER_07=1" in result.stdout
    assert not output_path.with_name("meeting_对比报告.txt").exists()
    ffmpeg_invocations = (
        (tmp_path / "ffmpeg-arguments.txt").read_text(encoding="utf-8").splitlines()
    )
    assert len(ffmpeg_invocations) == 3
    assert "-ar 24000" in ffmpeg_invocations[0]
    assert "-ar 16000" in ffmpeg_invocations[1]
    assert "chunk-0.wav" in ffmpeg_invocations[2]


@pytest.mark.parametrize("artifact_state", ["missing", "empty", "not_directory"])
def test_cli_when_diarization_artifacts_are_invalid_preserves_sentinels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact_state: str,
) -> None:
    # Given
    input_path = tmp_path / "meeting.m4a"
    _ = input_path.write_bytes(b"fake audio")
    output_path = tmp_path / "meeting.txt"
    _ = output_path.write_bytes(b"sentinel-output")
    report_path = output_path.with_name("meeting_对比报告.txt")
    _ = report_path.write_bytes(b"sentinel-report")
    reference_path = tmp_path / "reference.txt"
    _ = reference_path.write_text("reference", encoding="utf-8")
    model_dir = tmp_path / "models"
    expected_error_path = model_dir.resolve()
    if artifact_state == "not_directory":
        _ = model_dir.write_bytes(b"not a directory")
    elif artifact_state == "empty":
        segmentation_model = model_dir / SEGMENTATION_MODEL_RELATIVE_PATH
        segmentation_model.parent.mkdir(parents=True)
        _ = segmentation_model.write_bytes(b"")
        _ = (model_dir / EMBEDDING_MODEL_RELATIVE_PATH).write_bytes(b"embedding")
        expected_error_path = segmentation_model.resolve()
    _ = _install_fake_toolchain(tmp_path, monkeypatch)

    # When
    result = CliRunner().invoke(
        app,
        [
            str(input_path),
            "--output",
            str(output_path),
            "--reference",
            str(reference_path),
            "--diarization-model-dir",
            str(model_dir),
        ],
    )

    # Then
    assert result.exit_code == 2
    assert str(expected_error_path) in result.stderr
    assert output_path.read_bytes() == b"sentinel-output"
    assert report_path.read_bytes() == b"sentinel-report"
    assert not (tmp_path / "ffmpeg-arguments.txt").exists()


def test_cli_when_diarization_artifact_is_corrupt_preserves_sentinels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    input_path = tmp_path / "meeting.m4a"
    _ = input_path.write_bytes(b"fake audio")
    output_path = tmp_path / "meeting.txt"
    _ = output_path.write_bytes(b"sentinel-output")
    report_path = output_path.with_name("meeting_对比报告.txt")
    _ = report_path.write_bytes(b"sentinel-report")
    reference_path = tmp_path / "reference.txt"
    _ = reference_path.write_text("reference", encoding="utf-8")
    model_dir = tmp_path / "models"
    _write_model_artifacts(model_dir)
    corrupt_path = model_dir / SEGMENTATION_MODEL_RELATIVE_PATH
    _ = _install_fake_toolchain(tmp_path, monkeypatch)

    def fail_preflight(_config: DiarizationConfig) -> None:
        raise DiarizationConfigurationError(corrupt_path, "Protobuf parsing failed")

    monkeypatch.setattr("meeting_transcriber.pipeline.preflight_diarization", fail_preflight)

    # When
    result = CliRunner().invoke(
        app,
        [
            str(input_path),
            "--output",
            str(output_path),
            "--reference",
            str(reference_path),
            "--diarization-model-dir",
            str(model_dir),
        ],
    )

    # Then
    assert result.exit_code == 2
    assert str(corrupt_path) in result.stderr
    assert output_path.read_bytes() == b"sentinel-output"
    assert report_path.read_bytes() == b"sentinel-report"
    assert not (tmp_path / "ffmpeg-arguments.txt").exists()


def test_cli_when_diarization_flag_has_no_value_does_not_create_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    input_path = tmp_path / "meeting.m4a"
    _ = input_path.write_bytes(b"fake audio")
    output_path = tmp_path / "absent" / "meeting.txt"
    _ = _install_fake_toolchain(tmp_path, monkeypatch)

    # When
    result = CliRunner().invoke(
        app,
        [str(input_path), "--output", str(output_path), "--diarization-model-dir"],
    )

    # Then
    assert result.exit_code != 0
    assert not output_path.parent.exists()
