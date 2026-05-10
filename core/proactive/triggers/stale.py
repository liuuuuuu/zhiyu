"""久未联系触发器。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ..base_trigger import BaseTrigger


class StaleTrigger(BaseTrigger):
    """用户久未互动提醒。"""

    name = "stale"

    def check(self, messenger: Any) -> dict[str, Any] | None:
        return messenger._check_stale_user(datetime.now())
