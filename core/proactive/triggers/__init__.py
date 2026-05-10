"""内置主动消息触发器。"""

from .curiosity_trigger import CuriosityTrigger
from .emotion_care import EmotionCareTrigger
from .greeting import GreetingTrigger
from .info_share import InfoShareTrigger
from .memory_anniversary import MemoryAnniversaryTrigger
from .milestone import MilestoneTrigger
from .random_recall import RandomRecallTrigger
from .stale import StaleTrigger

__all__ = [
    "CuriosityTrigger",
    "EmotionCareTrigger",
    "GreetingTrigger",
    "InfoShareTrigger",
    "MemoryAnniversaryTrigger",
    "MilestoneTrigger",
    "RandomRecallTrigger",
    "StaleTrigger",
]
