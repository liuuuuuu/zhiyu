# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestTopicTracker:
    """Phase 8.2 对话主题追踪器测试。"""

    def test_topic_tracker_record_and_detect(self):
        """测试话题记录与检测流程。"""
        from core.topic_tracker import TopicTracker, VALID_TOPICS
        from unittest.mock import MagicMock

        mock_llm = MagicMock()
        # LLM 返回非检测间隔时使用默认值
        mock_llm.generate.return_value = '{"topic": "daily", "confidence": 0.8, "reasoning": "闲聊内容"}'

        tracker = TopicTracker(mock_llm)

        # 前两轮不触发 LLM 检测
        tracker.record("今天天气不错")
        tracker.record("是啊，出去玩吧")
        result1 = tracker.detect()
        assert result1.topic == "other"  # 未达间隔，返回默认

        # 第 3 轮触发检测
        tracker.record("去哪里玩呢")
        result2 = tracker.detect()
        assert result2.topic in VALID_TOPICS

    def test_topic_tracker_llm_failure_fallback(self):
        """测试 LLM 调用失败时降级。"""
        from core.topic_tracker import TopicTracker
        from unittest.mock import MagicMock

        mock_llm = MagicMock()
        mock_llm.generate.side_effect = Exception("API down")

        tracker = TopicTracker(mock_llm)
        tracker.record("第1轮")
        tracker.record("第2轮")
        tracker.record("第3轮")
        result = tracker.detect()
        # 失败应返回默认值
        assert result.topic == "other"
        assert not result.changed

    def test_topic_tracker_scene_suggestion(self):
        """测试话题→场景映射。"""
        from core.topic_tracker import TopicTracker
        from unittest.mock import MagicMock

        mock_llm = MagicMock()
        tracker = TopicTracker(mock_llm)

        # 直接设置内部状态测试映射
        tracker._current_topic = "emotional"
        assert tracker.suggested_scene() == "confiding"

        tracker._current_topic = "work_study"
        assert tracker.suggested_scene() == "discussion"

        tracker._current_topic = "hobby"
        assert tracker.suggested_scene() == "sharing"

        tracker._current_topic = "daily"
        assert tracker.suggested_scene() == "casual"

    def test_topic_tracker_reset(self):
        """测试追踪器重置。"""
        from core.topic_tracker import TopicTracker
        from unittest.mock import MagicMock

        mock_llm = MagicMock()
        tracker = TopicTracker(mock_llm)
        tracker.record("test1")
        tracker.record("test2")
        tracker.record("test3")
        tracker._current_topic = "emotional"

        tracker.reset()
        assert tracker.current_topic == "other"
        assert tracker._round_count == 0
        assert len(tracker._window) == 0
