"""Web UI 运行时状态与惰性初始化。"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from core.channels import BaseChannel, ConsoleChannel
from core.proactive import ProactiveManager

logger = logging.getLogger(__name__)


class _LazyEngineProxy:
    """代理 ChatEngine 属性访问，直到首次使用才真正初始化。"""

    def __init__(self, runtime: "WebRuntime") -> None:
        self._runtime = runtime

    def __getattr__(self, item: str) -> Any:
        return getattr(self._runtime.get_engine(), item)


class _WebInboxChannel(BaseChannel):
    """把主动消息写入 Web UI 的本地收件箱。"""

    name = "web-ui"

    def __init__(self, runtime: "WebRuntime") -> None:
        self._runtime = runtime

    async def send(self, user_id: str, message: str) -> None:
        self._runtime.append_proactive_inbox(user_id, message, self.name, "proactive")


class WebRuntime:
    """封装 Web UI 的引擎、主动消息和启动状态。"""

    def __init__(self, settings: Any, db_path_getter) -> None:
        self._settings = settings
        self._db_path_getter = db_path_getter
        self._engine_instance: Any | None = None
        self._proactive_inbox: list[dict[str, Any]] = []
        self._engine_proxy = _LazyEngineProxy(self)
        self._proactive_manager = ProactiveManager(
            channels=[ConsoleChannel(), _WebInboxChannel(self)],
            engine_getter=self.get_engine,
            user_ids_provider=lambda: ["default"],
        )

    @property
    def engine_proxy(self) -> _LazyEngineProxy:
        return self._engine_proxy

    @property
    def proactive_manager(self) -> ProactiveManager:
        return self._proactive_manager

    @property
    def proactive_inbox(self) -> list[dict[str, Any]]:
        return self._proactive_inbox

    def get_engine(self, user_id: str = "default"):
        """获取或创建 Web 模式使用的单例引擎。"""
        if self._engine_instance is None:
            from core.engine import ChatEngine
            from memory.models import init_db

            init_db(self._db_path_getter())
            self._engine_instance = ChatEngine(self._settings, user_id=user_id)
        return self._engine_instance

    def append_proactive_inbox(self, user_id: str, message: str, channel: str, trigger_type: str) -> None:
        """把已发送的主动消息保存到 Web UI 内部收件箱。"""
        content = message.strip()
        if not content:
            return

        self._proactive_inbox.insert(
            0,
            {
                "time": datetime.now().strftime("%m-%d %H:%M:%S"),
                "user_id": user_id,
                "channel": channel,
                "trigger_type": trigger_type,
                "content": content,
            },
        )
        del self._proactive_inbox[20:]

    def bootstrap(self) -> tuple[str, int]:
        """完成一次性 Web 启动清理，并返回状态文本与清理数量。"""
        engine = self.get_engine()
        removed = engine.run_forget_decay()
        return f"记忆 {engine._long_term.total_count} 条", removed