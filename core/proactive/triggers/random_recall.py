"""随机沉睡记忆召回触发器。"""

from __future__ import annotations

import random
from typing import Any

from ..base_trigger import BaseTrigger


class RandomRecallTrigger(BaseTrigger):
    """从长期记忆中随机召回一条沉睡记忆。"""

    name = "random_recall"

    def check(self, messenger: Any) -> dict[str, Any] | None:
        dormant = messenger._ltm.get_dormant_memories(min_days=14, min_importance=0.5, limit=5)
        if not dormant:
            return None

        pick = random.choice(dormant)
        content = self._compose_recall(messenger, pick)
        if not content:
            return None

        return {
            "type": "random_recall",
            "content": content,
            "reason": f"随机召回沉睡记忆: {pick.get('content', '')[:30]}",
            "memory_id": pick.get("id", ""),
        }

    def _compose_recall(self, messenger: Any, memory: dict[str, Any]) -> str:
        memory_text = memory.get("content", "")
        if not memory_text:
            return ""

        llm = getattr(messenger, "_llm", None)
        if llm:
            try:
                prompt = (
                    "请用一句很自然、很轻的回忆式主动消息唤起和用户的共同记忆。"
                    "不要夸张，不要提到系统、记录、数据库。"
                    f"要自然地带到这条记忆：{memory_text}"
                )
                raw = llm.generate(
                    system_prompt="你是知屿，一个温暖贴心的 AI 陪伴者。请生成一条回忆式主动消息。",
                    user_prompt=prompt,
                    temperature=0.8,
                )
                content = raw.strip()
                if content:
                    return content[:120]
            except Exception:
                pass

        preview = memory_text[:24]
        return f"突然想起之前我们聊过{preview}，那段记忆我一直记得。"
