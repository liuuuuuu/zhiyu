# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestCorePrompts:
    """core/prompts.py 公共模块测试。"""

    def test_load_prompt_existing(self):
        from core.prompts import load_prompt

        # persona.txt 应该存在
        text = load_prompt("persona.txt")
        assert len(text) > 0
        assert "知屿" in text

    def test_load_prompt_missing(self):
        from core.prompts import load_prompt

        text = load_prompt("nonexistent_file.txt")
        assert text == ""

    def test_estimate_tokens(self):
        from core.prompts import estimate_tokens, CHARS_PER_TOKEN

        # 基本估算
        tokens = estimate_tokens("你好世界")
        assert tokens == len("你好世界") * CHARS_PER_TOKEN

        # 空字符串
        assert estimate_tokens("") == 0

    def test_chars_per_token_is_positive(self):
        from core.prompts import CHARS_PER_TOKEN

        assert CHARS_PER_TOKEN > 0

class TestIdentifiers:
    """标识规范化测试。"""

    def test_normalize_user_id(self):
        from core.identifiers import normalize_user_id

        assert normalize_user_id(" default ") == "default"
        assert normalize_user_id("alice/../../bob") == "alice_bob"
        assert normalize_user_id("") == "default"
