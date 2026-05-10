"""HTTP webhook 主动消息通道。"""

from __future__ import annotations

import asyncio
import json
from urllib.error import URLError, HTTPError
from urllib.request import Request, urlopen

from .base import BaseChannel


class WebhookChannel(BaseChannel):
    """把主动消息推送到外部 HTTP webhook。"""

    name = "webhook"

    def __init__(self, webhook_url: str, timeout_seconds: int = 10) -> None:
        self._webhook_url = webhook_url.strip()
        self._timeout_seconds = max(1, int(timeout_seconds))

    async def send(self, user_id: str, message: str) -> int:
        payload = {
            "type": "proactive",
            "user_id": user_id,
            "message": message,
            "channel": self.name,
        }
        await asyncio.to_thread(self._post, payload)
        return 1

    def _post(self, payload: dict) -> None:
        request = Request(
            self._webhook_url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self._timeout_seconds) as response:
                response.read()
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"WebhookChannel 发送失败: {exc}") from exc