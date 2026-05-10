"""
知屿 (Zhiyu) 关系时间线

从记忆、会话、纠错事件聚合纵向时间轴，识别里程碑，
让用户感受与知屿的完整关系历程。
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class TimelineEvent:
    """时间线事件。"""

    event_id: str
    event_type: str  # "memory" | "conversation" | "correction" | "milestone"
    title: str
    summary: str
    timestamp: int  # Unix 时间戳（秒）
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def time_str(self) -> str:
        """格式化时间字符串。"""
        return datetime.fromtimestamp(self.timestamp).strftime("%Y-%m-%d %H:%M")

    @property
    def date_str(self) -> str:
        """日期字符串（用于分组）。"""
        return datetime.fromtimestamp(self.timestamp).strftime("%Y-%m")


class RelationshipTimeline:
    """关系时间线生成器。

    聚合记忆记录、会话记录、纠错记录，生成纵向时间轴，
    识别里程碑事件。

    Args:
        db_engine: SQLAlchemy 数据库引擎。
        user_id: 用户 ID。
    """

    def __init__(self, db_engine: Any, user_id: str = "default") -> None:
        self._db_engine = db_engine
        self._user_id = user_id

    def generate_timeline(self, limit: int = 50) -> list[TimelineEvent]:
        """生成完整时间线。

        从 memory_records、conversation_sessions、memory_corrections
        聚合事件，按时间排序，附加里程碑。

        Args:
            limit: 返回数量上限。

        Returns:
            时间线事件列表。
        """
        events: list[TimelineEvent] = []

        try:
            from sqlmodel import select
            from memory.models import MemoryRecord, MemoryCorrection

            with self._get_session() as session:
                # 1. 高重要性记忆事件
                mem_stmt = (
                    select(MemoryRecord)
                    .where(
                        MemoryRecord.user_id == self._user_id,
                        MemoryRecord.importance >= 0.7,
                    )
                    .order_by(MemoryRecord.created_at.desc())
                    .limit(limit)
                )
                memories = session.exec(mem_stmt).all()
                for m in memories:
                    events.append(TimelineEvent(
                        event_id=f"mem_{m.id[:8]}",
                        event_type="memory",
                        title=self._memory_title(m),
                        summary=m.content[:80],
                        timestamp=m.created_at,
                        metadata={
                            "category": m.category,
                            "importance": m.importance,
                        },
                    ))

                # 2. 纠错事件
                corr_stmt = (
                    select(MemoryCorrection)
                    .where(MemoryCorrection.user_id == self._user_id)
                    .order_by(MemoryCorrection.corrected_at.desc())
                    .limit(20)
                )
                corrections = session.exec(corr_stmt).all()
                for c in corrections:
                    events.append(TimelineEvent(
                        event_id=f"corr_{c.id[:8]}",
                        event_type="correction",
                        title="记忆纠正",
                        summary=f"{c.old_content[:30]} → {c.new_content[:30]}",
                        timestamp=c.corrected_at,
                        metadata={"source": c.source},
                    ))

        except Exception as e:
            logger.warning("时间线生成失败（数据库查询）: %s", e)

        # 3. 尝试添加会话事件
        try:
            self._add_conversation_events(events, limit=10)
        except Exception as e:
            logger.warning("时间线生成失败（会话查询）: %s", e)

        # 4. 按时间排序
        events.sort(key=lambda e: e.timestamp, reverse=True)

        # 5. 添加里程碑
        milestones = self._identify_milestones(events)
        events.extend(milestones)

        # 6. 重新排序并截断
        events.sort(key=lambda e: e.timestamp, reverse=True)
        return events[:limit]

    def get_milestone_events(self) -> list[TimelineEvent]:
        """获取里程碑事件。

        里程碑规则：
        - 首次记忆记录
        - 互动整百（第 100/200/300... 条记忆）
        - 首次纠错
        - 最活跃月份

        Returns:
            里程碑事件列表。
        """
        all_events = self.generate_timeline(limit=200)
        return self._identify_milestones(all_events)

    def _add_conversation_events(
        self, events: list[TimelineEvent], limit: int = 10
    ) -> None:
        """添加会话事件到时间线。"""
        try:
            from sqlmodel import select, text

            with self._get_session() as session:
                # 查询会话记录（兼容有无 conversations 表）
                try:
                    result = session.execute(
                        text(
                            "SELECT id, title, created_at FROM conversations "
                            "WHERE user_id = :uid "
                            "ORDER BY created_at DESC LIMIT :lim"
                        ),
                        {"uid": self._user_id, "lim": limit},
                    )
                    rows = result.fetchall()
                    for row in rows:
                        events.append(TimelineEvent(
                            event_id=f"conv_{str(row[0])[:8]}",
                            event_type="conversation",
                            title=row[1] or "新对话",
                            summary="一次对话",
                            timestamp=row[2],
                        ))
                except Exception:
                    pass  # conversations 表可能不存在

        except Exception as e:
            logger.debug("会话事件查询失败: %s", e)

    def _identify_milestones(
        self, events: list[TimelineEvent]
    ) -> list[TimelineEvent]:
        """从事件中识别里程碑。"""
        milestones: list[TimelineEvent] = []

        # 按类型分组
        mem_events = [e for e in events if e.event_type == "memory"]
        corr_events = [e for e in events if e.event_type == "correction"]

        if not mem_events:
            return milestones

        # 按 created_at 排序
        mem_events_sorted = sorted(mem_events, key=lambda e: e.timestamp)

        # 里程碑 1: 首次记忆
        first = mem_events_sorted[0]
        milestones.append(TimelineEvent(
            event_id="milestone_first",
            event_type="milestone",
            title="🌟 首次记忆",
            summary=f"我们开始记录的第一条记忆：{first.summary[:50]}",
            timestamp=first.timestamp,
            metadata={"milestone_type": "first_memory"},
        ))

        # 里程碑 2: 互动整百
        total = len(mem_events_sorted)
        for threshold in [10, 50, 100, 200, 500]:
            if total >= threshold:
                idx = threshold - 1
                if idx < len(mem_events_sorted):
                    target = mem_events_sorted[idx]
                    milestones.append(TimelineEvent(
                        event_id=f"milestone_{threshold}",
                        event_type="milestone",
                        title=f"🎯 第 {threshold} 条记忆",
                        summary=f"我们一起积累了 {threshold} 条记忆！",
                        timestamp=target.timestamp,
                        metadata={"milestone_type": f"memory_count_{threshold}"},
                    ))

        # 里程碑 3: 首次纠错
        if corr_events:
            first_corr = sorted(corr_events, key=lambda e: e.timestamp)[0]
            milestones.append(TimelineEvent(
                event_id="milestone_first_correction",
                event_type="milestone",
                title="🔧 首次记忆纠正",
                summary="你第一次纠正了我的记忆",
                timestamp=first_corr.timestamp,
                metadata={"milestone_type": "first_correction"},
            ))

        return milestones

    @staticmethod
    def _memory_title(memory: Any) -> str:
        """根据记忆分类生成标题。"""
        cat_labels = {
            "identity": "👤 身份信息",
            "preference": "💜 偏好",
            "event": "📅 事件",
            "opinion": "💭 观点",
            "relationship": "💞 关系",
            "fact": "📋 事实",
            "summary": "📝 对话摘要",
        }
        return cat_labels.get(
            getattr(memory, "category", ""),
            "🧠 记忆",
        )

    def _get_session(self) -> Any:
        """获取数据库会话。"""
        from memory.models import Session
        return Session(self._db_engine)

    def format_timeline_markdown(self, events: list[TimelineEvent] | None = None) -> str:
        """将时间线格式化为 Markdown。

        Args:
            events: 事件列表。None 则自动生成。

        Returns:
            Markdown 格式的时间线文本。
        """
        if events is None:
            events = self.generate_timeline()

        if not events:
            return "暂无时间线记录"

        type_icons = {
            "memory": "🧠",
            "conversation": "💬",
            "correction": "🔧",
            "milestone": "🌟",
        }

        lines = ["# 📜 我们的故事\n"]

        # 按月份分组
        current_month = ""
        for event in events:
            month = event.date_str
            if month != current_month:
                current_month = month
                lines.append(f"\n## {month}\n")

            icon = type_icons.get(event.event_type, "📌")
            lines.append(
                f"- {icon} **{event.title}** "
                f"*(%s)*\n  > %s"
                % (event.time_str, event.summary)
            )

        return "\n".join(lines)
