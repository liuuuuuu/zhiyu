"""SSE 主动消息通道。"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict

from .base import BaseChannel


class SSEBroker:
    """按 user_id 管理 SSE 订阅队列。"""

    def __init__(self) -> None:
        self._subscribers: dict[str, list[asyncio.Queue[str]]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def subscribe(self, user_id: str) -> asyncio.Queue[str]:
        queue: asyncio.Queue[str] = asyncio.Queue(maxsize=100)
        async with self._lock:
            self._subscribers[user_id].append(queue)
        return queue

    async def unsubscribe(self, user_id: str, queue: asyncio.Queue[str]) -> None:
        async with self._lock:
            queues = self._subscribers.get(user_id, [])
            if queue in queues:
                queues.remove(queue)
            if not queues and user_id in self._subscribers:
                self._subscribers.pop(user_id, None)

    async def publish(self, user_id: str, event: dict) -> int:
        payload = json.dumps(event, ensure_ascii=False)
        async with self._lock:
            queues = list(self._subscribers.get(user_id, []))

        sent = 0
        for q in queues:
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(payload)
                sent += 1
            except asyncio.QueueFull:
                continue
        return sent


class WebSSEChannel(BaseChannel):
    """通过 SSE broker 分发主动消息事件。"""

    name = "sse"

    def __init__(self, broker: SSEBroker) -> None:
        self._broker = broker

    async def send(self, user_id: str, message: str) -> int:
        return await self._broker.publish(
            user_id,
            {
                "type": "proactive",
                "message": message,
            },
        )
