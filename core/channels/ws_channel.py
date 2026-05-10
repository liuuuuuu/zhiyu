"""WebSocket 主动消息通道。"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict

from .base import BaseChannel


class WebSocketBroker:
    """按 user_id 管理 WebSocket 连接，用于推送主动消息。"""

    def __init__(self) -> None:
        self._connections: dict[str, list[asyncio.Queue[str]]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def subscribe(self, user_id: str) -> asyncio.Queue[str]:
        queue: asyncio.Queue[str] = asyncio.Queue(maxsize=100)
        async with self._lock:
            self._connections[user_id].append(queue)
        return queue

    async def unsubscribe(self, user_id: str, queue: asyncio.Queue[str]) -> None:
        async with self._lock:
            queues = self._connections.get(user_id, [])
            if queue in queues:
                queues.remove(queue)
            if not queues and user_id in self._connections:
                self._connections.pop(user_id, None)

    async def publish(self, user_id: str, event: dict) -> int:
        payload = json.dumps(event, ensure_ascii=False)
        async with self._lock:
            queues = list(self._connections.get(user_id, []))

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

    @property
    def active_users(self) -> list[str]:
        return list(self._connections.keys())


class WebSocketChannel(BaseChannel):
    """通过 WebSocket broker 分发主动消息。"""

    name = "websocket"

    def __init__(self, broker: WebSocketBroker) -> None:
        self._broker = broker

    async def send(self, user_id: str, message: str) -> int:
        return await self._broker.publish(
            user_id,
            {
                "type": "proactive",
                "content": message,
            },
        )
