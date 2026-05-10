"""早安/晚安触发器。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ..base_trigger import BaseTrigger


class GreetingTrigger(BaseTrigger):
    """按时间窗口触发早安或晚安。"""

    name = "greeting"

    def check(self, messenger: Any) -> dict[str, Any] | None:
        now = datetime.now()
        hour = now.hour

        if messenger.MORNING_START <= hour < messenger.MORNING_END:
            if messenger._last_greeting_type != "morning":
                messenger._last_greeting_type = "morning"
                return messenger._generate_greeting("morning", now)

        elif messenger.EVENING_START <= hour < messenger.EVENING_END:
            if messenger._last_greeting_type != "evening":
                messenger._last_greeting_type = "evening"
                return messenger._generate_greeting("evening", now)

        # 白天时段重置问候标记
        if 10 <= hour < 21:
            messenger._last_greeting_type = None

        return None
