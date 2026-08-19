from dataclasses import dataclass
from pathlib import Path
from typing import Final, Self, override

SEGMENTATION_MODEL_RELATIVE_PATH: Final = Path(
    "sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx"
)
EMBEDDING_MODEL_RELATIVE_PATH: Final = Path(
    "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
)
NUM_CLUSTERS: Final = -1
THRESHOLD: Final = 0.5
CLI_ERROR_EXIT_CODE: Final = 2


@dataclass(frozen=True, slots=True)
class DiarizationConfigurationError(Exception):
    path: Path
    reason: str

    @override
    def __str__(self) -> str:
        return f"diarization configuration error: {self.path}: {self.reason}"


@dataclass(frozen=True, slots=True)
class DiarizationCliError:
    exit_code: int
    message: str


@dataclass(frozen=True, slots=True)
class DiarizationConfig:
    segmentation_model: Path
    embedding_model: Path
    num_clusters: int
    threshold: float

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Path,
        *,
        num_clusters: int = NUM_CLUSTERS,
        threshold: float = THRESHOLD,
    ) -> Self:
        """Parse and validate the fixed diarization runtime contract."""
        resolved_model_dir = model_dir.resolve()
        _validate_runtime_config(resolved_model_dir, num_clusters, threshold)
        _validate_model_dir(resolved_model_dir)
        segmentation_model = _validated_model_path(
            resolved_model_dir / SEGMENTATION_MODEL_RELATIVE_PATH
        )
        embedding_model = _validated_model_path(resolved_model_dir / EMBEDDING_MODEL_RELATIVE_PATH)
        return cls(
            segmentation_model=segmentation_model,
            embedding_model=embedding_model,
            num_clusters=num_clusters,
            threshold=threshold,
        )


def to_cli_error(error: DiarizationConfigurationError) -> DiarizationCliError:
    return DiarizationCliError(exit_code=CLI_ERROR_EXIT_CODE, message=str(error))


def _validate_runtime_config(model_dir: Path, num_clusters: int, threshold: float) -> None:
    if num_clusters != NUM_CLUSTERS and num_clusters < 1:
        raise DiarizationConfigurationError(model_dir, "num_clusters must be -1 or positive")
    if threshold != THRESHOLD:
        raise DiarizationConfigurationError(model_dir, f"threshold must be {THRESHOLD}")


def _validate_model_dir(model_dir: Path) -> None:
    if not model_dir.exists():
        raise DiarizationConfigurationError(model_dir, "model directory does not exist")
    if not model_dir.is_dir():
        raise DiarizationConfigurationError(model_dir, "model directory is not a directory")


def _validated_model_path(model_path: Path) -> Path:
    if not model_path.exists():
        raise DiarizationConfigurationError(model_path, "model artifact does not exist")
    if not model_path.is_file():
        raise DiarizationConfigurationError(model_path, "model artifact is not a file")
    if model_path.stat().st_size == 0:
        raise DiarizationConfigurationError(model_path, "model artifact is empty")
    return model_path
