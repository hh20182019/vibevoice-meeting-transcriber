from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Final

HERMES_MODEL_ENV: Final = "MEETING_MINUTES_MODEL"
HERMES_BINARY_ENV: Final = "MEETING_HERMES_BIN"
DEFAULT_HERMES_MODEL: Final = "gpt-5.6-luna"
HERMES_TIMEOUT_SECONDS: Final = 300
HERMES_NOT_FOUND_ERROR: Final = "未找到 Hermes 命令, 请安装或设置 MEETING_HERMES_BIN"
HERMES_EMPTY_ERROR: Final = "Hermes 未生成会议纪要"
TRANSCRIPT_EMPTY_ERROR: Final = "转录文字为空, 无法生成会议纪要"
HERMES_FAILED_ERROR: Final = "Hermes 会议纪要生成失败, 请检查 Hermes 登录状态或模型配置"


def _hermes_binary() -> str:
    configured = os.environ.get(HERMES_BINARY_ENV, "").strip()
    if configured:
        return configured
    local_binary = Path.home() / ".local" / "bin" / "hermes"
    if local_binary.is_file():
        return str(local_binary)
    binary = shutil.which("hermes")
    if binary is None:
        raise RuntimeError(HERMES_NOT_FOUND_ERROR)
    return binary


def _prompt(transcript: str) -> str:
    return (
        "你是中文商务会议纪要整理助手。请根据下面的会议转录, "
        "生成一份准确、简洁、可执行的会议纪要。\n\n"
        "严格要求:\n"
        "1. 只使用转录中明确出现的信息, 不要臆造日期、人员姓名、结论、负责人或截止时间。\n"
        '2. 不确定的信息写"待确认", 不要猜测。\n'
        "3. 保留 SPEAKER_XX 标签; 如果转录中的标签已经被编辑成姓名, 也保留编辑后的姓名。\n"
        "4. 只输出 Markdown 正文, 不要输出解释、开场白或代码围栏。\n"
        "5. 使用以下结构:\n"
        "   - # 会议纪要\n"
        "   - ## 会议主题\n"
        "   - ## 核心结论\n"
        "   - ## 讨论要点\n"
        "   - ## 待办事项 (事项、负责人、截止时间)\n"
        "   - ## 待确认问题\n\n"
        "会议转录如下:\n"
        "---TRANSCRIPT---\n"
        f"{transcript}\n"
        "---END TRANSCRIPT---\n"
    )


def _clean_output(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1]).strip()
    if not cleaned:
        raise RuntimeError(HERMES_EMPTY_ERROR)
    return f"{cleaned}\n"


def generate_minutes(transcript: str) -> str:
    if not transcript.strip():
        raise ValueError(TRANSCRIPT_EMPTY_ERROR)
    model = os.environ.get(HERMES_MODEL_ENV, DEFAULT_HERMES_MODEL).strip() or DEFAULT_HERMES_MODEL
    completed = subprocess.run(
        [
            _hermes_binary(),
            "-z",
            _prompt(transcript),
            "--provider",
            "openai-codex",
            "--model",
            model,
            "--ignore-rules",
            "--no-restore-cwd",
        ],
        cwd=Path.home(),
        capture_output=True,
        text=True,
        timeout=HERMES_TIMEOUT_SECONDS,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(HERMES_FAILED_ERROR)
    return _clean_output(completed.stdout)
