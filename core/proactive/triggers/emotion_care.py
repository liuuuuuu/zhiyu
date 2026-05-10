"""情绪关怀触发器。"""

from __future__ import annotations

from typing import Any

from ..base_trigger import BaseTrigger


class EmotionCareTrigger(BaseTrigger):
    """连续负向情绪时发送关怀消息。"""

    name = "emotion"

    def check(self, messenger: Any) -> dict[str, Any] | None:
        return messenger._check_emotion_care()
