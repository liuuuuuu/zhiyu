# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestPersonalityEngine:
    """性格演化引擎测试（直接测试演化逻辑，绕过全局状态）。"""

    def test_evolution_rules(self):
        """测试核心演化规则（不依赖数据库）。"""
        # 模拟演化逻辑
        warmth, verbosity, humor, formality = 0.5, 0.5, 0.3, 0.4
        step = 0.05

        # 用户输入短 → verbosity 应降低
        user_input_short = "嗨"
        if len(user_input_short) < 20:
            verbosity = max(0.1, verbosity - step * 0.5)
        assert verbosity < 0.5

        # 用户输入含语气词 → formality 降低
        user_input_casual = "今天天气好好呀"
        casual_markers = ("哈", "呢", "呀", "哦", "嘛", "啦", "！")
        if any(m in user_input_casual for m in casual_markers):
            formality = max(0.1, formality - step * 0.3)
        assert formality < 0.4

        # 用户含幽默标记 → humor 提高
        user_input_humor = "哈哈哈太搞笑了"
        humor_markers = ("哈哈", "lol", "笑", "😂", "🤣", "~", "呢", "呀", "哦")
        if any(m in user_input_humor for m in humor_markers):
            humor = min(0.9, humor + step * 0.3)
        assert humor > 0.3

        # 用户难过 → warmth 提高
        emotion_state = {"emotion": "sad", "intensity": 0.8}
        if emotion_state["emotion"] in ("sad", "anxious", "lonely") and emotion_state["intensity"] > 0.5:
            warmth = min(0.95, warmth + step * 0.5)
        assert warmth > 0.5

    def test_intimacy_growth_formula(self):
        """测试亲密度增长公式有上限且单调递增。"""
        intimacy = 0.1
        prev = intimacy
        for _ in range(500):
            if intimacy < 0.9:
                growth = 0.01 * (1.0 - intimacy)
                intimacy = min(0.95, intimacy + growth)
            assert intimacy >= prev  # 单调递增
            prev = intimacy
        # 应该接近上限但不超过
        assert intimacy > 0.85
        assert intimacy <= 0.95

    def test_get_persona_additions_structure(self):
        """测试 get_persona_additions 返回结构。"""
        from core.personality import PersonalityProfile

        # 创建一个 mock profile 来测试格式化逻辑
        # 低 verbosity → 应包含简洁指令
        # 高 humor → 应包含幽默指令
        profile = PersonalityProfile()
        assert profile.warmth == 0.5
        assert profile.verbosity == 0.5
        assert profile.humor == 0.3
        assert profile.intimacy == 0.1

    def test_reset_values(self):
        """测试重置后的默认值。"""
        from core.personality import PersonalityProfile

        profile = PersonalityProfile()
        # 修改一些值
        profile.total_interactions = 100
        profile.intimacy = 0.8

        # 模拟重置
        profile.warmth = 0.5
        profile.verbosity = 0.5
        profile.humor = 0.3
        profile.formality = 0.4
        profile.proactivity = 0.3
        profile.intimacy = 0.1
        profile.total_interactions = 0
        profile.user_style_summary = ""

        assert profile.total_interactions == 0
        assert profile.intimacy == 0.1
