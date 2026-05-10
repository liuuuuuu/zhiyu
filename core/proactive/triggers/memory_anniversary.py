"""记忆纪念日触发器。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ..base_trigger import BaseTrigger


class MemoryAnniversaryTrigger(BaseTrigger):
    """基于事件类记忆的周年提醒。"""

    name = "memory_anniversary"

    def check(self, messenger: Any) -> dict[str, Any] | None:
        return messenger._check_memory_anniversary(datetime.now())
