"""里程碑触发器。"""

from __future__ import annotations

from typing import Any

from ..base_trigger import BaseTrigger


class MilestoneTrigger(BaseTrigger):
    """互动里程碑触发。"""

    name = "milestone"

    def check(self, messenger: Any) -> dict[str, Any] | None:
        profile = messenger._personality.profile
        return messenger._check_milestone(profile)
