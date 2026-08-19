from pathlib import Path

import pytest

from meeting_transcriber.diarization_config import (
    DiarizationConfig,
    DiarizationConfigurationError,
    to_cli_error,
)

SEGMENTATION_RELATIVE_PATH = Path("sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx")
EMBEDDING_RELATIVE_PATH = Path("3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx")


def _write_model_artifacts(model_dir: Path) -> None:
    _ = (model_dir / SEGMENTATION_RELATIVE_PATH).parent.mkdir(parents=True)
    _ = (model_dir / SEGMENTATION_RELATIVE_PATH).write_bytes(b"segmentation")
    _ = (model_dir / EMBEDDING_RELATIVE_PATH).write_bytes(b"embedding")


def test_config_from_model_dir_when_required_artifacts_are_non_empty(tmp_path: Path) -> None:
    # Given
    model_dir = tmp_path / "models"
    _write_model_artifacts(model_dir)

    # When
    config = DiarizationConfig.from_model_dir(model_dir)

    # Then
    assert config.segmentation_model == (model_dir / SEGMENTATION_RELATIVE_PATH).resolve()
    assert config.embedding_model == (model_dir / EMBEDDING_RELATIVE_PATH).resolve()
    assert config.num_clusters == -1
    assert config.threshold == 0.5


def test_config_from_model_dir_when_fixed_speaker_count_is_given(tmp_path: Path) -> None:
    # Given
    model_dir = tmp_path / "models"
    _write_model_artifacts(model_dir)

    # When
    config = DiarizationConfig.from_model_dir(model_dir, num_clusters=3)

    # Then
    assert config.num_clusters == 3


def test_config_from_model_dir_when_model_directory_is_missing(tmp_path: Path) -> None:
    # Given
    model_dir = tmp_path / "models"

    # When / Then
    with pytest.raises(DiarizationConfigurationError) as raised:
        _ = DiarizationConfig.from_model_dir(model_dir)

    assert raised.value.path == model_dir.resolve()
    assert raised.value.reason == "model directory does not exist"


def test_config_from_model_dir_when_required_model_file_is_missing(tmp_path: Path) -> None:
    # Given
    model_dir = tmp_path / "models"
    _write_model_artifacts(model_dir)
    missing_path = model_dir / EMBEDDING_RELATIVE_PATH
    missing_path.unlink()

    # When / Then
    with pytest.raises(DiarizationConfigurationError) as raised:
        _ = DiarizationConfig.from_model_dir(model_dir)

    assert raised.value.path == missing_path.resolve()
    assert raised.value.reason == "model artifact does not exist"


def test_config_from_model_dir_when_required_model_file_is_zero_bytes(tmp_path: Path) -> None:
    # Given
    model_dir = tmp_path / "models"
    _write_model_artifacts(model_dir)
    empty_path = model_dir / SEGMENTATION_RELATIVE_PATH
    _ = empty_path.write_bytes(b"")

    # When / Then
    with pytest.raises(DiarizationConfigurationError) as raised:
        _ = DiarizationConfig.from_model_dir(model_dir)

    assert raised.value.path == empty_path.resolve()
    assert raised.value.reason == "model artifact is empty"


def test_config_from_model_dir_when_model_path_is_not_a_directory(tmp_path: Path) -> None:
    # Given
    model_path = tmp_path / "models.onnx"
    _ = model_path.write_bytes(b"not a directory")

    # When / Then
    with pytest.raises(DiarizationConfigurationError) as raised:
        _ = DiarizationConfig.from_model_dir(model_path)

    assert raised.value.path == model_path.resolve()
    assert raised.value.reason == "model directory is not a directory"


@pytest.mark.parametrize(
    ("num_clusters", "threshold", "expected_reason"),
    [
        (0, 0.5, "num_clusters must be -1 or positive"),
        (-1, 0.25, "threshold must be 0.5"),
    ],
)
def test_config_from_model_dir_when_runtime_configuration_is_invalid(
    tmp_path: Path,
    num_clusters: int,
    threshold: float,
    expected_reason: str,
) -> None:
    # Given
    model_dir = tmp_path / "models"
    _write_model_artifacts(model_dir)

    # When / Then
    with pytest.raises(DiarizationConfigurationError) as raised:
        _ = DiarizationConfig.from_model_dir(
            model_dir,
            num_clusters=num_clusters,
            threshold=threshold,
        )

    assert raised.value.path == model_dir.resolve()
    assert raised.value.reason == expected_reason


def test_to_cli_error_when_configuration_is_invalid(tmp_path: Path) -> None:
    # Given
    model_dir = tmp_path / "models"
    expected_path = model_dir.resolve()

    # When
    with pytest.raises(DiarizationConfigurationError) as raised:
        _ = DiarizationConfig.from_model_dir(model_dir)
    cli_error = to_cli_error(raised.value)

    # Then
    assert cli_error.exit_code == 2
    assert (
        cli_error.message
        == f"diarization configuration error: {expected_path}: model directory does not exist"
    )
