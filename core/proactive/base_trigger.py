"""主动消息 Trigger 抽象。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseTrigger(ABC):
    """触发器基类。"""

    name: str = "base"

    @abstractmethod
    def check(self, messenger: Any) -> dict[str, Any] | None:
        """检查是否触发并返回消息。"""
        raise NotImplementedError
