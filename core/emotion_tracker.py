"""
知屿 (Zhiyu) 情绪连续性追踪模块

维护滑动窗口追踪最近 N 轮情绪状态，分析情绪趋势和模式。
为 LLM 提供跨轮次的情绪上下文，使回复更加连贯和贴心。

追踪指标：
- 情绪趋势（上升 / 下降 / 稳定）
- 主导情绪（最近窗口内最频繁的非 neutral 情绪）
- 连续负面轮次（用于触发额外的关怀引导）
- 平均情绪强度
"""

import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class EmotionTrend(str, Enum):
    """情绪趋势枚举。"""
    RISING = "rising"
    FALLING = "falling"
    STABLE = "stable"


# 负面情绪集合
_NEGATIVE_EMOTIONS = {"sadness", "anger", "anxiety", "loneliness", "frustration"}
# 积极情绪集合
_POSITIVE_EMOTIONS = {"joy", "love", "pride"}


@dataclass
class EmotionSnapshot:
    """单轮情绪快照。"""
    emotion: str
    intensity: float
    round_num: int
    reasoning: str = ""


@dataclass
class TrendAnalysis:
    """情绪趋势分析结果。"""

    trend: EmotionTrend
    dominant_emotion: str
    consecutive_negative: int
    consecutive_positive: int
    avg_intensity: float
    window_size: int
    guidance: str = ""

    @property
    def needs_extra_care(self) -> bool:
        """是否需要额外的关怀（连续 3+ 轮负面）。"""
        return self.consecutive_negative >= 3


class EmotionTracker:
    """情绪连续性追踪器。

    维护固定大小的滑动窗口，每轮对话后记录情绪快照，
    并提供趋势分析用于指导 AI 的回复风格。

    Args:
        window_size: 滑动窗口大小（默认 10 轮）。
    """

    def __init__(self, window_size: int = 10) -> None:
        self._window_size = window_size
        self._history: deque[EmotionSnapshot] = deque(maxlen=window_size)

    @property
    def history(self) -> list[EmotionSnapshot]:
        """返回历史快照列表（按时间正序）。"""
        return list(self._history)

    @property
    def current_count(self) -> int:
        """当前窗口中的快照数量。"""
        return len(self._history)

    def record(self, emotion: str, intensity: float, round_num: int, reasoning: str = "") -> None:
        """记录一轮情绪快照。

        Args:
            emotion: 情绪分类。
            intensity: 情绪强度 (0.0 ~ 1.0)。
            round_num: 对话轮次编号。
            reasoning: 情绪检测理由。
        """
        self._history.append(EmotionSnapshot(
            emotion=emotion,
            intensity=intensity,
            round_num=round_num,
            reasoning=reasoning,
        ))

    def analyze(self) -> TrendAnalysis:
        """分析当前窗口的情绪趋势。

        Returns:
            TrendAnalysis 包含趋势、主导情绪、连续状态和指导文本。
        """
        if not self._history:
            return TrendAnalysis(
                trend=EmotionTrend.STABLE,
                dominant_emotion="neutral",
                consecutive_negative=0,
                consecutive_positive=0,
                avg_intensity=0.0,
                window_size=0,
            )

        recent = list(self._history)

        if len(recent) < 2:
            return TrendAnalysis(
                trend=EmotionTrend.STABLE,
                dominant_emotion=recent[0].emotion,
                consecutive_negative=self._count_consecutive(recent, _NEGATIVE_EMOTIONS),
                consecutive_positive=self._count_consecutive(recent, _POSITIVE_EMOTIONS),
                avg_intensity=recent[0].intensity,
                window_size=1,
            )

        # ── 趋势判断：对比前后半段的平均强度 ──
        half = len(recent) // 2
        first_half = recent[:half]
        second_half = recent[half:]

        avg_first = sum(s.intensity for s in first_half) / len(first_half)
        avg_second = sum(s.intensity for s in second_half) / len(second_half)

        diff = avg_second - avg_first
        if diff > 0.1:
            trend = EmotionTrend.RISING
        elif diff < -0.1:
            trend = EmotionTrend.FALLING
        else:
            trend = EmotionTrend.STABLE

        # ── 主导情绪 ──
        emotion_counts: dict[str, int] = {}
        for s in recent:
            if s.emotion != "neutral":
                emotion_counts[s.emotion] = emotion_counts.get(s.emotion, 0) + 1
        dominant = max(emotion_counts, key=emotion_counts.get) if emotion_counts else "neutral"

        # ── 连续状态 ──
        consecutive_negative = self._count_consecutive(recent, _NEGATIVE_EMOTIONS)
        consecutive_positive = self._count_consecutive(recent, _POSITIVE_EMOTIONS)

        # ── 平均强度 ──
        avg_intensity = sum(s.intensity for s in recent) / len(recent)

        # ── 生成指导 ──
        guidance = self._generate_guidance(
            trend, dominant, consecutive_negative, consecutive_positive,
        )

        return TrendAnalysis(
            trend=trend,
            dominant_emotion=dominant,
            consecutive_negative=consecutive_negative,
            consecutive_positive=consecutive_positive,
            avg_intensity=avg_intensity,
            window_size=len(recent),
            guidance=guidance,
        )

    def _count_consecutive(
        self, recent: list[EmotionSnapshot], emotion_set: set[str],
    ) -> int:
        """从最近一轮向前计算连续出现目标情绪的轮数。"""
        count = 0
        for s in reversed(recent):
            if s.emotion in emotion_set:
                count += 1
            else:
                break
        return count

    def _generate_guidance(
        self,
        trend: EmotionTrend,
        dominant: str,
        consecutive_negative: int,
        consecutive_positive: int,
    ) -> str:
        """根据趋势分析生成额外的上下文指导文本。"""
        parts: list[str] = []

        # 连续负面 → 需要关怀
        if consecutive_negative >= 3:
            parts.append(
                "对方已经连续多轮情绪低落，请特别耐心地陪伴，不要急于给建议或转移话题。"
                "可以尝试用更温柔的方式关心对方的感受。"
            )
        elif consecutive_negative >= 2:
            parts.append("对方连续两轮情绪不太好，可以多给一些关心和温暖。")

        # 趋势性指导
        if trend == EmotionTrend.RISING and dominant in _POSITIVE_EMOTIONS:
            parts.append("对方情绪正在好转，可以继续在这个积极的氛围中交流。")
        elif trend == EmotionTrend.FALLING and dominant in _NEGATIVE_EMOTIONS:
            parts.append("对方情绪在走下坡路，请更加温柔、耐心地陪伴。")

        # 连续开心 → 共享喜悦
        if consecutive_positive >= 3:
            parts.append("对方最近一直很开心呢，可以一起享受这份好心情。")

        if not parts:
            return ""

        return "## 情绪趋势观察\n" + "\n".join(parts)

    def reset(self) -> None:
        """清空历史记录（用于新会话时选择性重置）。"""
        self._history.clear()
        logger.debug("情绪追踪器已重置")
