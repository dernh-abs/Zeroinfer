"""模型配置读取。

代码里**不内置任何默认模型**：模型名、兼容地址、API Key 全部由使用者填写。

来源优先级：命令行显式参数 > 进程环境变量 > zeroinfer.env

模板见 `02-项目原型/zeroinfer.env.example`，复制为 `zeroinfer.env` 后填入自己的值：

    ZEROINFER_TEACHER=your-model-name
    ZEROINFER_BASE_URL=https://api.example.com/v1
    ZEROINFER_API_KEY=sk-xxxx
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_FILE_NAME = "zeroinfer.env"


def find_env_file() -> Path | None:
    """从当前目录往上级找 zeroinfer.env；找不到再看包所在项目目录。"""
    here = Path.cwd().resolve()
    for d in (here, *here.parents[:4]):
        p = d / ENV_FILE_NAME
        if p.is_file():
            return p
    p = Path(__file__).resolve().parent.parent / ENV_FILE_NAME
    return p if p.is_file() else None


def load_env_file(path: Path | None = None) -> Path | None:
    """把 zeroinfer.env 里的 KEY=VALUE 补进 os.environ（不覆盖已设置的环境变量）。"""
    p = path or find_env_file()
    if p is None:
        return None
    try:
        lines = p.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return None
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val
    return p


def env_or_none(name: str) -> str | None:
    """读环境变量；空字符串视为未设置。"""
    value = os.environ.get(name, "").strip()
    return value or None
