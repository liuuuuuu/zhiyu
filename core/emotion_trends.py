"""
知屿 (Zhiyu) 长期情绪趋势分析模块

基于 A2 写入的情绪记忆，提供周/月级别的情绪聚合分析。
让知屿能说"感觉你这周心情不错"或"最近你好像有点焦虑"。
"""

import logging
import time
from datetime import datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)


class EmotionTrendAnalyzer:
    """长期情绪趋势分析器。

    从长期记忆中读取 [情绪记录] 条目，按时间段聚合分析。
    所有方法返回人类可读的文本片段，可直接注入问候语。

    Args:
        long_term: LongTermMemory 实例。
        user_id: 用户 ID。
    """

    # 情绪标签映射
    EMOTION_LABELS: dict[str, str] = {
        "joy": "开心", "sadness": "难过", "anxiety": "焦虑",
        "anger": "生气", "loneliness": "孤独", "love": "温暖",
        "confusion": "困惑", "neutral": "平静",
    }

    def __init__(self, long_term: Any, user_id: str = "default") -> None:
        self._ltm = long_term
        self._user_id = user_id

    def _query_emotion_records(
        self, since_ts: int, limit: int = 100,
    ) -> list[dict[str, Any]]:
        """查询情绪记忆记录。"""
        try:
            from memory.models import MemoryRecord, Session
            from sqlmodel import select

            with Session(self._ltm._db_engine) as session:
                statement = (
                    select(MemoryRecord)
                    .where(
                        MemoryRecord.user_id == self._user_id,
                        MemoryRecord.content.like("[情绪记录]%"),
                        MemoryRecord.created_at >= since_ts,
                    )
                    .order_by(MemoryRecord.created_at.desc())
                    .limit(limit)
                )
                records = session.exec(statement).all()

            results = []
            for r in records:
                emotion = "neutral"
                for e in ("joy", "sadness", "anxiety", "anger", "loneliness", "love", "confusion"):
                    if f"感到 {e}" in r.content:
                        emotion = e
                        break
                results.append({
                    "id": r.id,
                    "emotion": emotion,
                    "importance": r.importance,
                    "created_at": r.created_at,
                    "content": r.content,
                })
            return results
        except Exception as e:
            logger.debug("情绪记忆查询失败: %s", e)
            return []

    def get_weekly_summary(self) -> str | None:
        """过去 7 天的情绪概览。

        Returns:
            比如 "这周你开心的时候比较多呢" 或 "这周感觉你有点焦虑"。
        """
        now = time.time()
        week_ago = int(now - 7 * 86400)
        records = self._query_emotion_records(week_ago)

        if not records:
            return None

        counts: dict[str, int] = {}
        for r in records:
            e = r["emotion"]
            counts[e] = counts.get(e, 0) + 1

        # 找主导情绪
        if not counts:
            return None

        dominant = max(counts, key=counts.get)
        label = self.EMOTION_LABELS.get(dominant, dominant)
        total = sum(counts.values())

        if dominant in ("joy", "love"):
            if counts.get(dominant, 0) >= total * 0.5:
                return f"这周你{label}的时候比较多呢"
            return None

        if dominant in ("sadness", "anxiety", "anger", "loneliness"):
            if counts.get(dominant, 0) >= total * 0.4:
                return f"感觉这周你有点{label}，最近还好吗？"

        return None

    def get_weekly_trend(self) -> str | None:
        """近两周对比，判断情绪趋势。

        Returns:
            比如 "相比上周，这周你的心情好多了" 或 "最近你好像越来越焦虑了"。
        """
        now = time.time()
        this_week_start = int(now - 7 * 86400)
        last_week_start = int(now - 14 * 86400)
        last_week_end = this_week_start

        this_week = self._query_emotion_records(this_week_start)
        last_week = self._query_emotion_records(last_week_start, last_week_end)

        if len(this_week) < 2 or len(last_week) < 2:
            return None

        def _avg_positivity(records: list[dict]) -> float:
            score = 0.0
            for r in records:
                if r["emotion"] in ("joy", "love"):
                    score += r["importance"]
                elif r["emotion"] in ("sadness", "anxiety", "anger", "loneliness"):
                    score -= r["importance"]
            return score / max(len(records), 1)

        this_score = _avg_positivity(this_week)
        last_score = _avg_positivity(last_week)
        diff = this_score - last_score

        if diff > 0.15:
            return "相比之前，最近你的心情好多了 ✨"
        elif diff < -0.15:
            return "最近你看起来有些心事，我一直都在哦"
        return None

    def get_recent_emotional_event(self) -> str | None:
        """最近一次高强度情绪事件。

        如果有强度≥0.8 的情绪记录且距今不到 48 小时，返回提醒。
        用于开场白中自然提及。
        """
        now = int(time.time())
        two_days = 172800
        records = self._query_emotion_records(now - two_days, limit=10)

        high_intensity = [r for r in records if r["importance"] >= 0.8]
        if not high_intensity:
            return None

        latest = high_intensity[0]
        emotion = latest["emotion"]
        label = self.EMOTION_LABELS.get(emotion, emotion)

        if emotion in ("sadness", "anxiety", "anger", "loneliness"):
            hours_ago = (now - latest["created_at"]) // 3600
            if hours_ago < 12:
                return f"之前感觉到你有点{label}，现在好些了吗？"
            elif hours_ago < 48:
                return f"昨天感觉你情绪不太好，今天怎么样？"

        return None
