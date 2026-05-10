"""
知屿 (Zhiyu) Prompt 模板加载与全局常量

提供统一的 prompt 模板加载函数和项目中使用的共享常量。
"""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).parent.parent / "prompts"

# Token 估算系数：1 个字符约等于多少 token（中英混合保守估计）
CHARS_PER_TOKEN = 1.3


def load_prompt(filename: str) -> str:
    """加载 Prompt 模板文件。

    Args:
        filename: 模板文件名（相对于 prompts/ 目录）。

    Returns:
        模板文本内容（去首尾空白）。
        文件不存在时返回空字符串并记录警告。
    """
    path = _PROMPTS_DIR / filename
    if not path.exists():
        logger.warning("Prompt 模板不存在: %s", path)
        return ""
    return path.read_text(encoding="utf-8").strip()


def estimate_tokens(text: str) -> float:
    """粗略估算文本的 Token 数。

    使用统一的 CHARS_PER_TOKEN 系数，适用于中英混合内容。

    Args:
        text: 待估算的文本。

    Returns:
        估算的 Token 数。
    """
    return len(text) * CHARS_PER_TOKEN
