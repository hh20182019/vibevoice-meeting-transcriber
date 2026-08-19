from __future__ import annotations

import asyncio
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Annotated, Final, final
from urllib.parse import quote
from uuid import uuid4

import anyio
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from meeting_transcriber.diarization_config import (
    EMBEDDING_MODEL_RELATIVE_PATH,
    SEGMENTATION_MODEL_RELATIVE_PATH,
)
from meeting_transcriber.email_delivery import is_valid_email, send_minutes_email
from meeting_transcriber.meeting_minutes import generate_minutes
from meeting_transcriber.pipeline import Toolchain, TranscriptionConfig, run_transcription
from meeting_transcriber.speaker_profiles import DEFAULT_SPEAKER_PROFILES_PATH, SpeakerProfileStore
from meeting_transcriber.transcript import (
    EngineOutputError,
    Segment,
    extract_transcript_labels,
)

if TYPE_CHECKING:
    from meeting_transcriber.voiceprints import SpeakerEmbedding

APP_DIR: Final = Path(__file__).parent
WEB_DIR: Final = APP_DIR / "web"
UPLOAD_DIR: Final = Path(".meeting-transcriber-web")
MAX_UPLOAD_BYTES: Final = 2 * 1024 * 1024 * 1024
VOICEPRINT_MODEL_ENV: Final = "MEETING_VOICEPRINT_MODEL"
MIN_DIARIZATION_SPEAKERS: Final = 2
ALLOWED_SUFFIXES: Final = frozenset({".m4a", ".mp3", ".wav", ".mp4", ".aac", ".flac", ".ogg"})
DEFAULT_HOTWORDS_PATH: Final = Path.home() / ".config" / "meeting-transcriber" / "hotwords.txt"
DEFAULT_VOICEPRINT_MODEL_PATH: Final = (
    Path.home()
    / ".config"
    / "meeting-transcriber"
    / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
)
DEFAULT_DIARIZATION_MODEL_DIR: Final = (
    Path.home() / ".config" / "meeting-transcriber" / "diarization"
)
ASR_BACKEND_ENV: Final = "MEETING_ASR_BACKEND"
QWEN_ASR_BINARY_ENV: Final = "MEETING_QWEN_ASR_BINARY"
QWEN_ASR_MODEL_ENV: Final = "MEETING_QWEN_ASR_MODEL"
FORCED_ALIGNER_MODEL_ENV: Final = "MEETING_FORCED_ALIGNER_MODEL"
DEFAULT_QWEN_ASR_BINARY: Final = Path("/Users/jeanhh/qwen-asr/qwen_asr")
DEFAULT_QWEN_ASR_MODEL: Final = Path(
    "/Users/jeanhh/Library/Application Support/OpenLess/models/qwen3-asr/qwen3-asr-1.7b"
)
DEFAULT_FORCED_ALIGNER_SNAPSHOTS_DIR: Final = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--Qwen--Qwen3-ForcedAligner-0.6B"
    / "snapshots"
)
RAW_SUFFIX_BY_CONTENT_TYPE: Final = {
    "audio/m4a": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/mp4": ".m4a",
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/aac": ".aac",
    "audio/flac": ".flac",
    "audio/ogg": ".ogg",
    "application/ogg": ".ogg",
    "video/mp4": ".mp4",
}


@final
class Job:
    __slots__ = (
        "error",
        "input_path",
        "job_id",
        "log",
        "minutes",
        "output_path",
        "progress",
        "segments",
        "speaker_embeddings",
        "stage",
        "status",
    )

    error: str | None
    input_path: Path
    job_id: str
    log: list[str]
    minutes: str | None
    output_path: Path
    progress: int
    segments: tuple[Segment, ...]
    speaker_embeddings: tuple[SpeakerEmbedding, ...]
    stage: str
    status: str

    def __init__(self, job_id: str, input_path: Path, output_path: Path) -> None:
        self.job_id = job_id
        self.input_path = input_path
        self.output_path = output_path
        self.status = "queued"
        self.progress = 0
        self.stage = "等待中"
        self.log = []
        self.segments = ()
        self.speaker_embeddings = ()
        self.minutes = None
        self.error = None


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock: Lock = Lock()

    def add(self, job: Job) -> None:
        with self._lock:
            self._jobs[job.job_id] = job

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        return job

    def update(self, job_id: str, **changes: str | int | None) -> None:
        with self._lock:
            job = self._jobs[job_id]
            for key, value in changes.items():
                setattr(job, key, value)


store = JobStore()
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="meeting-transcriber")
app = FastAPI(title="会议语音转录")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


def _toolchain() -> Toolchain:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        message = "未找到 ffmpeg/ffprobe; 请先安装 FFmpeg"
        raise RuntimeError(message)
    backend = os.environ.get(ASR_BACKEND_ENV, "qwen").strip().lower()
    if backend == "qwen":
        qwen_binary = Path(os.environ.get(QWEN_ASR_BINARY_ENV, str(DEFAULT_QWEN_ASR_BINARY)))
        qwen_model = Path(os.environ.get(QWEN_ASR_MODEL_ENV, str(DEFAULT_QWEN_ASR_MODEL)))
        return Toolchain(
            ffmpeg=Path(ffmpeg),
            ffprobe=Path(ffprobe),
            engine=qwen_binary,
            model=str(qwen_model),
            asr_backend="qwen",
            forced_aligner_model=_forced_aligner_model_path(),
        )
    if backend != "vibevoice":
        message = f"不支持的 ASR 后端: {backend}"
        raise RuntimeError(message)
    return Toolchain(
        ffmpeg=Path(ffmpeg),
        ffprobe=Path(ffprobe),
        engine=Path(sys.executable),
        model="mlx-community/VibeVoice-ASR-4bit",
    )


def _forced_aligner_model_path() -> Path | None:
    configured = os.environ.get(FORCED_ALIGNER_MODEL_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()
    if not DEFAULT_FORCED_ALIGNER_SNAPSHOTS_DIR.is_dir():
        return None
    candidates = tuple(
        path
        for path in DEFAULT_FORCED_ALIGNER_SNAPSHOTS_DIR.iterdir()
        if path.is_dir()
        and (path / "config.json").is_file()
        and (path / "model.safetensors").is_file()
    )
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def _voiceprint_model_path() -> Path | None:
    configured = os.environ.get(VOICEPRINT_MODEL_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()
    return DEFAULT_VOICEPRINT_MODEL_PATH if DEFAULT_VOICEPRINT_MODEL_PATH.is_file() else None


def _diarization_model_dir() -> Path | None:
    segmentation_model = DEFAULT_DIARIZATION_MODEL_DIR / SEGMENTATION_MODEL_RELATIVE_PATH
    embedding_model = DEFAULT_DIARIZATION_MODEL_DIR / EMBEDDING_MODEL_RELATIVE_PATH
    if (
        segmentation_model.is_file()
        and embedding_model.is_file()
        and _diarization_num_clusters() >= MIN_DIARIZATION_SPEAKERS
    ):
        return DEFAULT_DIARIZATION_MODEL_DIR
    return None


def _diarization_num_clusters() -> int:
    profiles = SpeakerProfileStore.load(DEFAULT_SPEAKER_PROFILES_PATH)
    return profiles.speaker_count if profiles.speaker_count >= MIN_DIARIZATION_SPEAKERS else -1


def _run_job(job: Job, hotwords: str | None) -> None:
    def report(percent: int, stage: str) -> None:
        store.update(job.job_id, progress=percent, stage=stage)

    store.update(job.job_id, status="running", progress=2, stage="准备中")
    try:
        result = run_transcription(
            TranscriptionConfig(
                input_path=job.input_path,
                output_path=job.output_path,
                reference_path=None,
                toolchain=_toolchain(),
                hotwords=hotwords,
                progress_callback=report,
                diarization_model_dir=_diarization_model_dir(),
                diarization_num_clusters=_diarization_num_clusters(),
                voiceprint_model_path=_voiceprint_model_path(),
                speaker_profiles_path=DEFAULT_SPEAKER_PROFILES_PATH,
            )
        )
        job.segments = result.segments_data
        job.speaker_embeddings = result.speaker_embeddings
        store.update(
            job.job_id,
            status="done",
            progress=100,
            stage=f"完成: {result.segments} 段, {result.speakers} 位说话人",
        )
    except (EngineOutputError, OSError, RuntimeError, TypeError, ValueError) as error:
        store.update(job.job_id, status="error", stage="失败", error=str(error))


async def _save_upload(upload: UploadFile, target: Path) -> None:
    size = 0
    with target.open("wb") as destination:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                await anyio.Path(target).unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="音频文件不能超过 2GB")
            _ = destination.write(chunk)


async def _save_raw_body(request: Request, target: Path) -> None:
    size = 0
    with target.open("wb") as destination:
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                await anyio.Path(target).unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="音频文件不能超过 2GB")
            _ = destination.write(chunk)


def _resolve_hotwords(hotwords: str | None) -> str | None:
    text = hotwords.strip() if hotwords else ""
    if not text and DEFAULT_HOTWORDS_PATH.is_file():
        text = DEFAULT_HOTWORDS_PATH.read_text(encoding="utf-8")
    return text.strip() or None


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(
        content=(WEB_DIR / "index.html").read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/jobs")
async def create_job(
    upload: Annotated[UploadFile, File(alias="file")],
    hotwords: Annotated[str | None, Form()] = None,
) -> dict[str, str]:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail="仅支持 m4a、mp3、wav、mp4、aac、flac、ogg")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    job_id = uuid4().hex
    input_path = UPLOAD_DIR / f"{job_id}{suffix}"
    output_path = UPLOAD_DIR / f"{job_id}.txt"
    await _save_upload(upload, input_path)
    job = Job(job_id=job_id, input_path=input_path, output_path=output_path)
    store.add(job)
    _ = executor.submit(_run_job, job, _resolve_hotwords(hotwords))
    return {"job_id": job_id}


@app.post("/api/jobs/raw")
async def create_raw_job(request: Request) -> dict[str, str]:
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type.startswith("multipart/form-data"):
        raise HTTPException(status_code=400, detail="请使用表单上传或音频直传")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    job_id = uuid4().hex
    input_path = UPLOAD_DIR / f"{job_id}{RAW_SUFFIX_BY_CONTENT_TYPE.get(media_type, '.m4a')}"
    output_path = UPLOAD_DIR / f"{job_id}.txt"
    await _save_raw_body(request, input_path)
    job = Job(job_id=job_id, input_path=input_path, output_path=output_path)
    store.add(job)
    _ = executor.submit(_run_job, job, _resolve_hotwords(None))
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, str | int | None]:
    job = store.get(job_id)
    return {
        "job_id": job.job_id,
        "status": job.status,
        "progress": job.progress,
        "stage": job.stage,
        "log": "\n".join(job.log),
        "error": job.error,
        "result": job.output_path.read_text(encoding="utf-8") if job.status == "done" else None,
    }


@app.get("/api/jobs/{job_id}/download")
async def download_job(job_id: str) -> FileResponse:
    job = store.get(job_id)
    if job.status != "done" or not job.output_path.is_file():
        raise HTTPException(status_code=409, detail="转录尚未完成")
    return FileResponse(job.output_path, media_type="text/plain", filename="会议转录.txt")


@app.put("/api/jobs/{job_id}/result")
async def update_job_result(job_id: str, payload: dict[str, str]) -> dict[str, bool]:
    job = store.get(job_id)
    if job.status != "done" or not job.output_path.is_file():
        raise HTTPException(status_code=409, detail="转录尚未完成")
    text = payload.get("text")
    if text is None:
        raise HTTPException(status_code=400, detail="缺少转录文本")
    previous_text = job.output_path.read_text(encoding="utf-8")
    _enroll_replaced_speakers(job, previous_text, text)
    _ = job.output_path.write_text(text, encoding="utf-8")
    job.minutes = None
    return {"ok": True}


def _enroll_replaced_speakers(job: Job, previous_text: str, updated_text: str) -> None:
    if not job.speaker_embeddings:
        return
    previous_labels = extract_transcript_labels(previous_text)
    updated_labels = extract_transcript_labels(updated_text)
    if len(previous_labels) != len(job.segments) or len(updated_labels) != len(job.segments):
        return
    embeddings = {item.speaker: item.vector for item in job.speaker_embeddings}
    vectors_by_name: dict[str, list[tuple[float, ...]]] = {}
    for segment, previous_label, updated_label in zip(
        job.segments,
        previous_labels,
        updated_labels,
        strict=True,
    ):
        if previous_label == updated_label or updated_label.startswith("SPEAKER_"):
            continue
        vector = embeddings.get(segment.speaker)
        if vector is not None:
            vectors_by_name.setdefault(updated_label, []).append(vector)
    if not vectors_by_name:
        return
    profiles = SpeakerProfileStore.load(DEFAULT_SPEAKER_PROFILES_PATH)
    for name, vectors in vectors_by_name.items():
        for vector in vectors:
            profiles.register(name, vector)
    profiles.save()


def _completed_job(job_id: str) -> Job:
    job = store.get(job_id)
    if job.status != "done" or not job.output_path.is_file():
        raise HTTPException(status_code=409, detail="转录尚未完成")
    return job


async def _minutes_for_job(job: Job) -> str:
    if job.minutes is None:
        transcript = job.output_path.read_text(encoding="utf-8")
        try:
            job.minutes = await asyncio.to_thread(generate_minutes, transcript)
        except (OSError, RuntimeError, ValueError, TimeoutError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
    return job.minutes


@app.get("/api/jobs/{job_id}/minutes")
async def get_job_minutes(job_id: str) -> dict[str, str]:
    return {"text": await _minutes_for_job(_completed_job(job_id))}


@app.get("/api/jobs/{job_id}/minutes/download")
async def download_job_minutes(job_id: str) -> Response:
    text = await _minutes_for_job(_completed_job(job_id))
    return Response(
        content=text,
        media_type="text/plain",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote('会议纪要.txt')}"},
    )


@app.post("/api/jobs/{job_id}/minutes/email")
async def email_job_minutes(job_id: str, payload: dict[str, str]) -> dict[str, bool]:
    address = payload.get("email", "").strip()
    if not is_valid_email(address):
        raise HTTPException(status_code=400, detail="请输入有效的邮件地址")
    minutes = await _minutes_for_job(_completed_job(job_id))
    try:
        await asyncio.to_thread(send_minutes_email, address, minutes)
    except (OSError, RuntimeError, TimeoutError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {"ok": True}


@app.get("/api/hotwords")
async def get_hotwords() -> dict[str, str]:
    path = Path.home() / ".config" / "meeting-transcriber" / "hotwords.txt"
    return {"text": path.read_text(encoding="utf-8") if path.is_file() else ""}


@app.post("/api/hotwords")
async def save_hotwords(payload: dict[str, str]) -> dict[str, bool]:
    text = payload.get("text", "")
    path = Path.home() / ".config" / "meeting-transcriber" / "hotwords.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(text, encoding="utf-8")
    return {"ok": True}
