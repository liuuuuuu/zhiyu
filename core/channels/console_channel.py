"""控制台通道：用于本地调试和 CLI 兼容输出。"""

from __future__ import annotations

import logging

from .base import BaseChannel

logger = logging.getLogger(__name__)


class ConsoleChannel(BaseChannel):
    """把主动消息输出到日志。"""

    name = "console"

    def __init__(self, count_as_delivery: bool = True) -> None:
        self._count_as_delivery = count_as_delivery

    async def send(self, user_id: str, message: str) -> int:
        logger.info("[proactive][%s] %s", user_id, message)
        return 1 if self._count_as_delivery else 0
