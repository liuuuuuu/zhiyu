"""知屿通用标识处理工具。"""

from __future__ import annotations

import re

_DEFAULT_USER_ID = "default"
_SAFE_USER_ID_PATTERN = re.compile(r"[^a-zA-Z0-9_-]+")


def normalize_user_id(user_id: str | None) -> str:
    """将外部输入的用户标识规范化为安全的内部 ID。"""
    if not user_id:
        return _DEFAULT_USER_ID

    normalized = user_id.strip()
    if not normalized:
        return _DEFAULT_USER_ID

    normalized = _SAFE_USER_ID_PATTERN.sub("_", normalized)
    normalized = normalized.strip("_")
    return normalized or _DEFAULT_USER_ID
