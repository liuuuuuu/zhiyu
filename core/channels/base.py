"""主动消息通道抽象层。"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseChannel(ABC):
    """主动消息通道基类。"""

    name: str = "base"

    @abstractmethod
    async def send(self, user_id: str, message: str) -> int:
        """发送消息并返回实际送达数。"""
        raise NotImplementedError
