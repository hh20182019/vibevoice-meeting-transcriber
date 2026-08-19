from pathlib import Path
from typing import Never

import pytest
from fastapi.testclient import TestClient

from meeting_transcriber import web
from meeting_transcriber.pipeline import TranscriptionConfig
from meeting_transcriber.speaker_profiles import SpeakerProfileStore
from meeting_transcriber.transcript import Segment
from meeting_transcriber.voiceprints import SpeakerEmbedding
from meeting_transcriber.web import Job, app, store


def test_web_when_home_page_is_requested_serves_the_ui() -> None:
    # Given
    client = TestClient(app)

    # When
    response = client.get("/")

    # Then
    assert response.status_code == 200
    assert "会议转录 · 本地版" in response.text
    assert "app.css" in response.text
    assert "app.js?v=" in response.text
    assert response.headers["cache-control"] == "no-store"


def test_web_when_static_asset_is_requested_serves_css() -> None:
    # Given
    client = TestClient(app)

    # When
    response = client.get("/static/app.css")

    # Then
    assert response.status_code == 200
    assert "--primary: #2f6fed" in response.text


def test_web_toolchain_defaults_to_qwen_asr(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given
    monkeypatch.delenv("MEETING_ASR_BACKEND", raising=False)
    monkeypatch.delenv("MEETING_QWEN_ASR_BINARY", raising=False)
    monkeypatch.delenv("MEETING_QWEN_ASR_MODEL", raising=False)

    # When
    toolchain = web._toolchain()

    # Then
    assert toolchain.asr_backend == "qwen"
    assert toolchain.engine == web.DEFAULT_QWEN_ASR_BINARY
    assert toolchain.model == str(web.DEFAULT_QWEN_ASR_MODEL)


def test_web_toolchain_uses_configured_forced_aligner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configured = tmp_path / "forced-aligner"
    monkeypatch.setenv(web.FORCED_ALIGNER_MODEL_ENV, str(configured))

    toolchain = web._toolchain()

    assert toolchain.forced_aligner_model == configured


def test_web_when_audio_suffix_is_unsupported_returns_bad_request(tmp_path: Path) -> None:
    # Given
    client = TestClient(app)
    audio_path = tmp_path / "meeting.txt"
    _ = audio_path.write_bytes(b"not audio")

    # When
    with audio_path.open("rb") as audio:
        response = client.post("/api/jobs", files={"file": (audio_path.name, audio, "text/plain")})

    # Then
    assert response.status_code == 400
    assert response.json()["detail"] == "仅支持 m4a、mp3、wav、mp4、aac、flac、ogg"


def test_web_when_upload_without_hotwords_falls_back_to_saved_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    saved = tmp_path / "hotwords.txt"
    _ = saved.write_text("AGV\nEAP\n", encoding="utf-8")
    monkeypatch.setattr("meeting_transcriber.web.DEFAULT_HOTWORDS_PATH", saved)
    submitted: list[tuple[object, str | None]] = []
    monkeypatch.setattr(
        "meeting_transcriber.web.executor.submit",
        lambda fn, job, hotwords: submitted.append((job, hotwords)),
    )
    client = TestClient(app)

    # When
    audio_path = tmp_path / "meeting.m4a"
    _ = audio_path.write_bytes(b"not real audio")
    with audio_path.open("rb") as audio:
        response = client.post("/api/jobs", files={"file": (audio_path.name, audio, "audio/mp4")})

    # Then
    assert response.status_code == 200
    _, hotwords = submitted[0]
    assert hotwords == "AGV\nEAP"


def test_web_when_raw_audio_is_posted_creates_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    monkeypatch.setattr("meeting_transcriber.web.DEFAULT_HOTWORDS_PATH", tmp_path / "missing.txt")
    submitted: list[tuple[object, str | None]] = []
    monkeypatch.setattr(
        "meeting_transcriber.web.executor.submit",
        lambda fn, job, hotwords: submitted.append((job, hotwords)),
    )
    client = TestClient(app)

    # When
    response = client.post(
        "/api/jobs/raw",
        content=b"fake-audio-bytes",
        headers={"Content-Type": "application/octet-stream"},
    )

    # Then
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    job, hotwords = submitted[0]
    assert job.job_id == job_id
    assert job.input_path.suffix == ".m4a"
    assert hotwords is None


def test_web_when_raw_endpoint_receives_multipart_returns_bad_request() -> None:
    # Given
    client = TestClient(app)

    # When
    response = client.post(
        "/api/jobs/raw",
        content=b"x",
        headers={"Content-Type": "multipart/form-data; boundary=test"},
    )

    # Then
    assert response.status_code == 400


def test_web_when_completed_result_is_updated_saves_edited_text(
    tmp_path: Path,
) -> None:
    # Given
    client = TestClient(app)
    job = Job("edit-test", tmp_path / "meeting.m4a", tmp_path / "meeting.txt")
    job.status = "done"
    job.minutes = "旧纪要\n"
    _ = job.output_path.write_text("SPEAKER_00 0:00:00\n原文\n", encoding="utf-8")
    store.add(job)

    # When
    response = client.put(
        "/api/jobs/edit-test/result",
        json={"text": "主持人 0:00:00\n修改后的内容\n"},
    )

    # Then
    assert response.status_code == 200
    assert job.output_path.read_text(encoding="utf-8") == "主持人 0:00:00\n修改后的内容\n"
    assert job.minutes is None


def test_web_when_speaker_is_replaced_enrolls_voiceprint_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    profiles_path = tmp_path / "speaker-profiles.json"
    monkeypatch.setattr("meeting_transcriber.web.DEFAULT_SPEAKER_PROFILES_PATH", profiles_path)
    client = TestClient(app)
    job = Job("voiceprint-edit-test", tmp_path / "meeting.m4a", tmp_path / "meeting.txt")
    job.status = "done"
    job.segments = (Segment(0.0, 1.0, 0, "原文"),)
    job.speaker_embeddings = (SpeakerEmbedding(0, (1.0, 0.0)),)
    _ = job.output_path.write_text("SPEAKER_00 0:00:00\n原文\n", encoding="utf-8")
    store.add(job)

    # When
    response = client.put(
        "/api/jobs/voiceprint-edit-test/result",
        json={"text": "主持人 0:00:00\n原文\n"},
    )

    # Then
    assert response.status_code == 200
    saved = SpeakerProfileStore.load(profiles_path)
    assert saved.match((1.0, 0.0)) == "主持人"


def test_web_when_diarization_assets_are_available_passes_them_to_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    model_dir = tmp_path / "diarization-models"
    monkeypatch.setattr(web, "_diarization_model_dir", lambda: model_dir, raising=False)
    monkeypatch.setattr(web, "_diarization_num_clusters", lambda: 3, raising=False)
    monkeypatch.setattr(web, "_voiceprint_model_path", lambda: None)
    captured: list[TranscriptionConfig] = []

    def stop_after_capture(config: TranscriptionConfig) -> Never:
        captured.append(config)
        message = "test-stop"
        raise RuntimeError(message)

    monkeypatch.setattr(web, "run_transcription", stop_after_capture)
    job = Job("diarization-config-test", tmp_path / "meeting.m4a", tmp_path / "meeting.txt")
    job.input_path.write_bytes(b"audio")
    store.add(job)

    # When
    web._run_job(job, None)

    # Then
    assert captured[0].diarization_model_dir == model_dir
    assert captured[0].diarization_num_clusters == 3


def test_web_when_result_update_references_missing_job_returns_not_found() -> None:
    # Given
    client = TestClient(app)

    # When
    response = client.put("/api/jobs/not-found/result", json={})

    # Then
    assert response.status_code == 404


def test_web_when_minutes_are_requested_generates_and_downloads_cached_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    client = TestClient(app)
    job = Job("minutes-test", tmp_path / "meeting.m4a", tmp_path / "meeting.txt")
    job.status = "done"
    _ = job.output_path.write_text("SPEAKER_00 0:00:00\n确定下周跟进。\n", encoding="utf-8")
    store.add(job)

    def fake_generate_minutes(transcript: str) -> str:
        return "# 会议纪要\n\n## 核心结论\n- 下周跟进\n"

    monkeypatch.setattr("meeting_transcriber.web.generate_minutes", fake_generate_minutes)

    # When
    response = client.get("/api/jobs/minutes-test/minutes")
    download = client.get("/api/jobs/minutes-test/minutes/download")

    # Then
    assert response.status_code == 200
    assert response.json()["text"].startswith("# 会议纪要")
    assert download.status_code == 200
    assert download.text == response.json()["text"]
    assert "attachment" in download.headers["content-disposition"]
    assert "filename*=UTF-8''" in download.headers["content-disposition"]


def test_web_when_minutes_email_has_invalid_address_returns_bad_request(tmp_path: Path) -> None:
    # Given
    client = TestClient(app)
    job = Job("email-test", tmp_path / "meeting.m4a", tmp_path / "meeting.txt")
    job.status = "done"
    _ = job.output_path.write_text("SPEAKER_00 0:00:00\n内容\n", encoding="utf-8")
    store.add(job)

    # When
    response = client.post("/api/jobs/email-test/minutes/email", json={"email": "invalid"})

    # Then
    assert response.status_code == 400
    assert response.json()["detail"] == "请输入有效的邮件地址"


def test_web_when_minutes_email_is_valid_sends_cached_minutes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given
    sent: list[tuple[str, str]] = []
    client = TestClient(app)
    job = Job("email-success-test", tmp_path / "meeting.m4a", tmp_path / "meeting.txt")
    job.status = "done"
    job.minutes = "# 会议纪要\n"
    _ = job.output_path.write_text("转录内容\n", encoding="utf-8")
    store.add(job)

    def fake_send_minutes_email(recipient: str, minutes: str) -> None:
        sent.append((recipient, minutes))

    monkeypatch.setattr("meeting_transcriber.web.send_minutes_email", fake_send_minutes_email)

    # When
    response = client.post(
        "/api/jobs/email-success-test/minutes/email", json={"email": "qa@example.com"}
    )

    # Then
    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert sent == [("qa@example.com", "# 会议纪要\n")]
