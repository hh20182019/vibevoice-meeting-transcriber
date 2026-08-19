import shutil
import sys
from pathlib import Path
from typing import Annotated, Final

import typer

from meeting_transcriber.diarization_config import DiarizationConfigurationError, to_cli_error
from meeting_transcriber.pipeline import Toolchain, TranscriptionConfig, run_transcription

app = typer.Typer(no_args_is_help=True)
DEFAULT_HOTWORDS_PATH: Final = Path.home() / ".config" / "meeting-transcriber" / "hotwords.txt"


def _load_hotwords(inline: str | None) -> str | None:
    source_text = inline
    if source_text is None and DEFAULT_HOTWORDS_PATH.is_file():
        source_text = DEFAULT_HOTWORDS_PATH.read_text(encoding="utf-8")
    if source_text is None:
        return None
    normalized = "\n".join(
        line.strip() for line in source_text.replace(",", "\n").splitlines() if line.strip()
    )
    return normalized or None


@app.command()
def transcribe(
    input_path: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, resolve_path=True),
    ],
    output_path: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="输出 TXT 路径; 省略时写到录音旁的 `文件名转录.txt`。"),
    ] = None,
    reference_path: Annotated[
        Path | None,
        typer.Option(
            "--reference",
            exists=True,
            dir_okay=False,
            readable=True,
            resolve_path=True,
            help="可选的 TXT 基准, 用于生成对比报告。",
        ),
    ] = None,
    diarization_model_dir: Annotated[
        Path | None,
        typer.Option("--diarization-model-dir", resolve_path=True),
    ] = None,
    hotwords: Annotated[
        str | None,
        typer.Option("--hotwords", help="一次性热词, 使用逗号或换行分隔。"),
    ] = None,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        message = "ffmpeg is not available on PATH"
        raise typer.BadParameter(message)

    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        message = "ffprobe is not available on PATH"
        raise typer.BadParameter(message)

    toolchain = Toolchain(
        ffmpeg=Path(ffmpeg),
        ffprobe=Path(ffprobe),
        engine=Path(sys.executable),
        model="mlx-community/VibeVoice-ASR-4bit",
    )
    if not toolchain.engine.is_file():
        message = f"missing runtime artifact: {toolchain.engine}"
        raise typer.BadParameter(message)

    try:
        effective_output_path = output_path or input_path.with_name(f"{input_path.stem}转录.txt")
        result = run_transcription(
            TranscriptionConfig(
                input_path=input_path,
                output_path=effective_output_path.resolve(),
                reference_path=reference_path,
                toolchain=toolchain,
                hotwords=_load_hotwords(hotwords),
                diarization_model_dir=diarization_model_dir,
            )
        )
    except DiarizationConfigurationError as error:
        cli_error = to_cli_error(error)
        typer.echo(f"错误: {cli_error.message}", err=True)
        raise typer.Exit(code=cli_error.exit_code) from error
    typer.echo(f"转录文件: {result.output_path}")
    typer.echo(f"说话人: {result.speakers}, 段落: {result.segments}")
    typer.echo(f"独立说话人分离: {'已启用' if result.diarization_enabled else '未启用'}")
    typer.echo(f"分离标签已分配段落数: {result.diarization_assigned_segments}")
    typer.echo(f"沿用原标签段落数: {result.diarization_fallback_segments}")
    distribution = "、".join(
        f"SPEAKER_{speaker:02d}={count}" for speaker, count in result.speaker_summary.distribution
    )
    typer.echo(f"说话人段落分布: {distribution}")
    if result.quality_warning is not None:
        typer.echo(f"质量提示: {result.quality_warning}")
    if result.report_path is not None:
        typer.echo(f"对比报告: {result.report_path}")
