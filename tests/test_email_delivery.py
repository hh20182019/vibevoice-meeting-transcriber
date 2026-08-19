import subprocess

import pytest

from meeting_transcriber.email_delivery import send_minutes_email


def test_send_minutes_email_uses_gog_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, "sent", "")

    monkeypatch.setattr(
        "meeting_transcriber.email_delivery._gog_binary", lambda: "/opt/homebrew/bin/gog"
    )
    monkeypatch.setattr("meeting_transcriber.email_delivery.subprocess.run", fake_run)
    monkeypatch.setenv("MEETING_GOG_ACCOUNT", "sender@example.com")

    # When
    send_minutes_email("recipient@example.com", "# 会议纪要\n")

    # Then
    command, kwargs = calls[0]
    assert command == [
        "/opt/homebrew/bin/gog",
        "gmail",
        "send",
        "--no-input",
        "--account",
        "sender@example.com",
        "--to",
        "recipient@example.com",
        "--subject",
        "会议纪要",
        "--body-file",
        "-",
    ]
    assert kwargs["input"] == "# 会议纪要\n"
