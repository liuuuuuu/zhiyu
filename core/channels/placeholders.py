"""预留通道骨架。"""

from __future__ import annotations

from .base import BaseChannel


class WeChatChannel(BaseChannel):
    name = "wechat"

    async def send(self, user_id: str, message: str) -> None:
        raise NotImplementedError("WeChatChannel 尚未实现")


class TelegramChannel(BaseChannel):
    name = "telegram"

    async def send(self, user_id: str, message: str) -> None:
        raise NotImplementedError("TelegramChannel 尚未实现")


class DingTalkChannel(BaseChannel):
    name = "dingtalk"

    async def send(self, user_id: str, message: str) -> None:
        raise NotImplementedError("DingTalkChannel 尚未实现")
