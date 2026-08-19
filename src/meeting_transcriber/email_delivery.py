from __future__ import annotations

import os
import re
import shutil
import smtplib
import subprocess
from email.message import EmailMessage
from pathlib import Path
from typing import Final

EMAIL_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
GOG_BINARY_ENV: Final = "MEETING_GOG_BIN"
GOG_ACCOUNT_ENV: Final = "MEETING_GOG_ACCOUNT"
GOG_TIMEOUT_SECONDS: Final = 60
GOG_FAILED_ERROR: Final = "gog 邮件发送失败, 请检查 Gmail 授权状态或收件人地址"
SMTP_HOST_ERROR: Final = "未配置邮件服务器, 请设置 MEETING_SMTP_HOST"
SMTP_PORT_ERROR: Final = "MEETING_SMTP_PORT 必须是数字"
SMTP_SENDER_ERROR: Final = "未配置发件人, 请设置 MEETING_SMTP_FROM"


def is_valid_email(address: str) -> bool:
    return bool(EMAIL_PATTERN.fullmatch(address)) and "\r" not in address and "\n" not in address


def _gog_binary() -> str | None:
    configured = os.environ.get(GOG_BINARY_ENV, "").strip()
    if configured:
        return configured
    homebrew_binary = Path("/opt/homebrew/bin/gog")
    if homebrew_binary.is_file():
        return str(homebrew_binary)
    return shutil.which("gog")


def _send_with_gog(binary: str, recipient: str, minutes: str) -> None:
    command = [binary, "gmail", "send", "--no-input"]
    account = os.environ.get(GOG_ACCOUNT_ENV, "").strip()
    if account:
        command.extend(["--account", account])
    command.extend(["--to", recipient, "--subject", "会议纪要", "--body-file", "-"])
    completed = subprocess.run(
        command,
        cwd=Path.home(),
        input=minutes,
        capture_output=True,
        text=True,
        timeout=GOG_TIMEOUT_SECONDS,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(GOG_FAILED_ERROR)


def _send_with_smtp(recipient: str, minutes: str) -> None:
    host = os.environ.get("MEETING_SMTP_HOST", "").strip()
    if not host:
        raise RuntimeError(SMTP_HOST_ERROR)
    try:
        port = int(os.environ.get("MEETING_SMTP_PORT", "587"))
    except ValueError as error:
        raise RuntimeError(SMTP_PORT_ERROR) from error
    username = os.environ.get("MEETING_SMTP_USERNAME", "").strip()
    password = os.environ.get("MEETING_SMTP_PASSWORD", "")
    sender = os.environ.get("MEETING_SMTP_FROM", "").strip() or username
    if not sender:
        raise RuntimeError(SMTP_SENDER_ERROR)

    message = EmailMessage()
    message["Subject"] = "会议纪要"
    message["From"] = sender
    message["To"] = recipient
    message.set_content(minutes)

    use_ssl = os.environ.get("MEETING_SMTP_SSL", "0").lower() in {"1", "true", "yes"}
    client_type = smtplib.SMTP_SSL if use_ssl else smtplib.SMTP
    with client_type(host, port, timeout=30) as client:
        if not use_ssl:
            _ = client.starttls()
        if username:
            _ = client.login(username, password)
        _ = client.send_message(message)


def send_minutes_email(recipient: str, minutes: str) -> None:
    binary = _gog_binary()
    if binary is not None:
        _send_with_gog(binary, recipient, minutes)
        return
    _send_with_smtp(recipient, minutes)
