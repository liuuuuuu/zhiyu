"""信息分享触发器。"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any
from urllib.parse import quote_plus
from urllib.request import urlopen

from ..base_trigger import BaseTrigger


class InfoShareTrigger(BaseTrigger):
    """天气与日历信息分享。"""

    name = "info_share"

    def __init__(self, weather_location: str = "Beijing") -> None:
        self._weather_location = weather_location

    def check(self, messenger: Any) -> dict[str, Any] | None:
        weather = self._fetch_weather()
        reminders = self._extract_calendar_reminders(messenger)

        if not weather and not reminders:
            return None

        parts: list[str] = []
        if weather:
            parts.append(weather)
        if reminders:
            parts.extend(reminders)

        return {
            "type": "info_share",
            "content": "；".join(parts),
            "reason": "天气/日历信息分享",
        }

    def _fetch_weather(self) -> str:
        location = quote_plus(self._weather_location)
        url = f"https://wttr.in/{location}?format=j1"
        try:
            with urlopen(url, timeout=3) as response:
                payload = json.loads(response.read().decode("utf-8"))

            current = (payload.get("current_condition") or [{}])[0]
            desc = ((current.get("weatherDesc") or [{}])[0]).get("value", "天气良好")
            temp_c = current.get("temp_C", "")
            feels = current.get("FeelsLikeC", "")
            if temp_c and feels:
                return f"{self._weather_location}今天{desc}，气温{temp_c}℃，体感{feels}℃"
            return f"{self._weather_location}今天{desc}"
        except Exception:
            return ""

    def _extract_calendar_reminders(self, messenger: Any) -> list[str]:
        reminders: list[str] = []
        today = datetime.now()
        memories = messenger._ltm.list_all(category="event")
        patterns = [
            re.compile(rf"{today.year}[/-]{today.month:02d}[/-]{today.day:02d}"),
            re.compile(rf"{today.month:02d}[/-]{today.day:02d}"),
            re.compile(rf"{today.month}月{today.day}日"),
        ]

        for mem in memories:
            content = mem.get("content", "")
            if not content:
                continue
            if any(pattern.search(content) for pattern in patterns):
                reminders.append(f"今天的记忆提醒：{content[:40]}")
                if len(reminders) >= 2:
                    break

        return reminders
