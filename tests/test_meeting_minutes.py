import subprocess

import pytest

from meeting_transcriber.meeting_minutes import generate_minutes


def test_generate_minutes_uses_hermes_and_removes_markdown_fence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, "```markdown\n# 会议纪要\n```\n", "")

    monkeypatch.setattr("meeting_transcriber.meeting_minutes.subprocess.run", fake_run)

    # When
    minutes = generate_minutes("SPEAKER_00 0:00:00\n请确认报价。\n")

    # Then
    assert minutes == "# 会议纪要\n"
    assert calls[0][0][1] == "-z"
    assert "请确认报价" in calls[0][0][2]


def test_generate_minutes_when_transcript_is_empty_raises() -> None:
    with pytest.raises(ValueError, match="转录文字为空"):
        _ = generate_minutes("\n")
