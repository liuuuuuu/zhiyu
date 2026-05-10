# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestShortTermMemory:
    """ShortTermMemory 单元测试。"""

    def test_add_turn_and_get_recent(self):
        from memory.short_term import ShortTermMemory
        st = ShortTermMemory()
        st.add_turn("你好", "嗨！")
        st.add_turn("我叫小明", "你好小明！")
        st.add_turn("我喜欢猫", "猫很可爱！")

        turns = st.get_recent_turns(2)
        assert len(turns) == 2
        assert turns[0]["question"] == "我叫小明"
        assert turns[1]["question"] == "我喜欢猫"

    def test_max_rounds_limit(self):
        from memory.short_term import ShortTermMemory
        st = ShortTermMemory()
        for i in range(25):
            st.add_turn(f"q{i}", f"a{i}")
        assert st.turn_count == 20
        turns = st.get_recent_turns()
        # 最老的应该被丢弃
        assert turns[0]["question"] == "q5"

    def test_clear(self):
        from memory.short_term import ShortTermMemory
        st = ShortTermMemory()
        st.add_turn("test", "reply")
        assert st.turn_count == 1
        st.clear()
        assert st.turn_count == 0
        assert st.get_recent_turns() == []
