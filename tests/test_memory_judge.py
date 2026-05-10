# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestMemoryJudge:
    """MemoryJudge 单元测试。"""

    def test_should_trigger_by_round_count(self):
        from core.memory_judge import MemoryJudge

        mock_llm = MagicMock()
        mock_lt = MagicMock()
        judge = MemoryJudge(mock_llm, mock_lt)

        # round_count % 5 == 0 时应触发
        assert judge.should_trigger("随便聊聊", 5) is True
        assert judge.should_trigger("随便聊聊", 10) is True

    def test_should_trigger_by_keyword(self):
        from core.memory_judge import MemoryJudge

        mock_llm = MagicMock()
        mock_lt = MagicMock()
        judge = MemoryJudge(mock_llm, mock_lt)

        # 包含关键词应触发
        assert judge.should_trigger("我叫小明", 1) is True
        assert judge.should_trigger("我喜欢猫", 2) is True

    def test_clean_json_response(self):
        from core.memory_judge import MemoryJudge

        # 带 Markdown 代码块
        assert MemoryJudge._clean_json_response('```json\n{"facts": []}\n```') == '{"facts": []}'
        assert MemoryJudge._clean_json_response('```\n{"facts": []}\n```') == '{"facts": []}'

        # 纯 JSON
        assert MemoryJudge._clean_json_response('{"facts": []}') == '{"facts": []}'

    def test_format_conversation(self):
        from core.memory_judge import MemoryJudge

        mock_llm = MagicMock()
        mock_lt = MagicMock()
        judge = MemoryJudge(mock_llm, mock_lt)

        turns = [
            {"question": "你好", "answer": "嗨！"},
            {"question": "我叫小明", "answer": "你好小明！"},
        ]
        text = judge._format_conversation(turns)
        assert "用户: 你好" in text
        assert "知屿: 嗨！" in text

    def test_normalize_keywords(self):
        from core.memory_judge import MemoryJudge

        assert MemoryJudge._normalize_keywords(["腾讯", "工作", "腾讯", " "]) == ["腾讯", "工作"]
        assert MemoryJudge._normalize_keywords("腾讯, 工作, 加班") == ["腾讯", "工作", "加班"]
        assert MemoryJudge._normalize_keywords("   ") == []
        assert MemoryJudge._normalize_keywords(None) == []
