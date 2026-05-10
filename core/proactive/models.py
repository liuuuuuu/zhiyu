"""主动消息领域模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
import time


@dataclass
class ProactiveEnvelope:
    """主动消息统一载体。"""

    user_id: str
    message_type: str
    content: str
    dedupe_key: str
    created_at: int = field(default_factory=lambda: int(time.time()))
    requires_llm: bool = False
