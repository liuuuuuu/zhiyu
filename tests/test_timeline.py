"""关系时间线测试。

覆盖 RelationshipTimeline 的：
- 事件生成（记忆/纠错事件聚合）
- 里程碑识别（首次记忆、整百、首次纠错）
- 时间线格式化（Markdown 输出）
- 空数据处理
"""

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def timeline():
    """创建 RelationshipTimeline 实例（mock DB）。"""
    mock_engine = MagicMock()
    from core.timeline import RelationshipTimeline
    return RelationshipTimeline(mock_engine, user_id="test_user")


class TestTimelineEvent:
    """TimelineEvent 数据类测试。"""

    def test_time_str(self):
        """时间格式化。"""
        from core.timeline import TimelineEvent
        event = TimelineEvent(
            event_id="e1",
            event_type="memory",
            title="test",
            summary="test summary",
            timestamp=int(time.time()),
        )
        assert len(event.time_str) == 16  # YYYY-MM-DD HH:MM

    def test_date_str(self):
        """日期格式化。"""
        from core.timeline import TimelineEvent
        ts = int(time.mktime(time.strptime("2025-03-15", "%Y-%m-%d")))
        event = TimelineEvent(
            event_id="e1", event_type="memory",
            title="test", summary="test", timestamp=ts,
        )
        assert event.date_str == "2025-03"


class TestMemoryTitle:
    """记忆标题生成测试。"""

    def test_identity_title(self):
        """身份分类标题。"""
        mock_mem = MagicMock()
        mock_mem.category = "identity"
        from core.timeline import RelationshipTimeline
        assert "身份" in RelationshipTimeline._memory_title(mock_mem)

    def test_preference_title(self):
        """偏好分类标题。"""
        mock_mem = MagicMock()
        mock_mem.category = "preference"
        from core.timeline import RelationshipTimeline
        assert "偏好" in RelationshipTimeline._memory_title(mock_mem)

    def test_unknown_category_fallback(self):
        """未知分类回退。"""
        mock_mem = MagicMock()
        mock_mem.category = "unknown_cat"
        from core.timeline import RelationshipTimeline
        assert "记忆" in RelationshipTimeline._memory_title(mock_mem)


class TestMilestoneIdentification:
    """里程碑识别测试。"""

    def test_first_memory_milestone(self):
        """首次记忆里程碑。"""
        from core.timeline import RelationshipTimeline, TimelineEvent

        events = [
            TimelineEvent(
                event_id="mem_1", event_type="memory",
                title="记忆1", summary="内容1",
                timestamp=1000, metadata={"category": "fact"},
            ),
            TimelineEvent(
                event_id="mem_2", event_type="memory",
                title="记忆2", summary="内容2",
                timestamp=2000, metadata={"category": "fact"},
            ),
        ]

        milestones = RelationshipTimeline._identify_milestones(None, events)
        first = [m for m in milestones if m.metadata.get("milestone_type") == "first_memory"]
        assert len(first) == 1
        assert first[0].timestamp == 1000

    def test_count_milestone_10(self):
        """10 条记忆里程碑。"""
        from core.timeline import RelationshipTimeline, TimelineEvent

        events = [
            TimelineEvent(
                event_id=f"mem_{i}", event_type="memory",
                title=f"记忆{i}", summary=f"内容{i}",
                timestamp=1000 + i * 100,
                metadata={"category": "fact"},
            )
            for i in range(12)  # 12 条记忆
        ]

        milestones = RelationshipTimeline._identify_milestones(None, events)
        count_10 = [m for m in milestones if m.metadata.get("milestone_type") == "memory_count_10"]
        assert len(count_10) == 1

    def test_first_correction_milestone(self):
        """首次纠错里程碑。"""
        from core.timeline import RelationshipTimeline, TimelineEvent

        events = [
            TimelineEvent(
                event_id="mem_1", event_type="memory",
                title="记忆1", summary="内容1",
                timestamp=1000,
            ),
            TimelineEvent(
                event_id="corr_1", event_type="correction",
                title="纠错1", summary="纠正内容",
                timestamp=2000,
            ),
        ]

        milestones = RelationshipTimeline._identify_milestones(None, events)
        corr_ms = [m for m in milestones if m.metadata.get("milestone_type") == "first_correction"]
        assert len(corr_ms) == 1
        assert corr_ms[0].timestamp == 2000

    def test_empty_events_no_milestones(self):
        """空事件不产生里程碑。"""
        from core.timeline import RelationshipTimeline
        milestones = RelationshipTimeline._identify_milestones(None, [])
        assert milestones == []


class TestGenerateTimeline:
    """时间线生成测试。"""

    def test_empty_database(self, timeline):
        """空数据库返回空时间线。"""
        # mock _get_session 返回空结果
        timeline._get_session = MagicMock()

        mock_session = MagicMock()
        mock_session.__enter__ = MagicMock(return_value=mock_session)
        mock_session.__exit__ = MagicMock(return_value=False)
        mock_session.exec.return_value.all.return_value = []

        timeline._get_session.return_value = mock_session

        result = timeline.generate_timeline()
        assert isinstance(result, list)


class TestFormatMarkdown:
    """Markdown 格式化测试。"""

    def test_format_basic(self):
        """基本格式化输出。"""
        from core.timeline import RelationshipTimeline, TimelineEvent

        events = [
            TimelineEvent(
                event_id="e1", event_type="memory",
                title="身份信息", summary="用户叫小明",
                timestamp=int(time.time()),
            ),
            TimelineEvent(
                event_id="e2", event_type="milestone",
                title="首次记忆", summary="开始记录",
                timestamp=int(time.time()) - 100,
            ),
        ]

        tl = RelationshipTimeline(MagicMock(), "test")
        md = tl.format_timeline_markdown(events)
        assert "# 📜 我们的故事" in md
        assert "身份信息" in md
        assert "首次记忆" in md

    def test_format_empty(self):
        """空事件列表提示。"""
        from core.timeline import RelationshipTimeline
        tl = RelationshipTimeline(MagicMock(), "test")
        md = tl.format_timeline_markdown([])
        assert "暂无" in md

    def test_format_auto_generate(self, timeline):
        """自动生成并格式化。"""
        # mock _get_session 返回空
        mock_session = MagicMock()
        mock_session.__enter__ = MagicMock(return_value=mock_session)
        mock_session.__exit__ = MagicMock(return_value=False)
        mock_session.exec.return_value.all.return_value = []

        with patch.object(timeline, '_get_session', return_value=mock_session):
            md = timeline.format_timeline_markdown()

        assert "暂无" in md
