# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestConversationSummarizer:
    """ConversationSummarizer 单元测试。"""

    def test_should_summarize_threshold(self):
        from core.summarizer import ConversationSummarizer

        mock_llm = MagicMock()
        summarizer = ConversationSummarizer(mock_llm)

        # 16 轮 / 20 容量 = 80%，应触发
        assert summarizer.should_summarize(16, 20) is True
        assert summarizer.should_summarize(17, 20) is True

        # 10 轮 / 20 容量 = 50%，不触发
        assert summarizer.should_summarize(10, 20) is False

    def test_summarize_success(self):
        from core.summarizer import ConversationSummarizer

        mock_llm = MagicMock()
        mock_llm.generate.return_value = "用户提到了喜欢猫。"

        summarizer = ConversationSummarizer(mock_llm)
        turns = [
            {"question": "我喜欢猫", "answer": "猫很可爱！你喜欢什么品种？"},
            {"question": "英短", "answer": "英短蓝猫很萌！"},
        ]
        result = summarizer.summarize(turns)
        assert result == "用户提到了喜欢猫。"
        mock_llm.generate.assert_called_once()

    def test_summarize_empty_turns(self):
        from core.summarizer import ConversationSummarizer

        mock_llm = MagicMock()
        summarizer = ConversationSummarizer(mock_llm)
        assert summarizer.summarize([]) == ""
        mock_llm.generate.assert_not_called()

    def test_summarize_llm_failure(self):
        from core.summarizer import ConversationSummarizer

        mock_llm = MagicMock()
        mock_llm.generate.side_effect = Exception("API Error")

        summarizer = ConversationSummarizer(mock_llm)
        turns = [{"question": "测试", "answer": "回复"}]
        result = summarizer.summarize(turns)
        assert result == ""  # 失败返回空字符串
