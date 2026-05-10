# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestScenePersonality:
    """场景化人格测试。"""

    def test_determine_scene_confiding_by_negative(self):
        from core.personality import determine_scene
        scene = determine_scene("sadness", 3)
        assert scene == "confiding"

    def test_determine_scene_confiding_by_emotion(self):
        from core.personality import determine_scene
        scene = determine_scene("loneliness", 0)
        assert scene == "confiding"

    def test_determine_scene_sharing(self):
        from core.personality import determine_scene
        scene = determine_scene("joy", 0)
        assert scene == "sharing"

    def test_determine_scene_discussion(self):
        from core.personality import determine_scene
        long_input = (
            "我最近在研究机器学习和深度学习的区别，你能不能帮我分析一下？"
            "具体来说，我想了解它们在算法原理、适用场景、以及实际应用方面有什么不同。"
            "另外，强化学习属于哪个范畴？还有 Transformer 架构的出现对这两个领域分别产生了什么影响？"
        )
        assert len(long_input) > 80, "test input must be > 80 chars"
        scene = determine_scene("neutral", 0, long_input)
        assert scene == "discussion"

    def test_determine_scene_casual(self):
        from core.personality import determine_scene
        scene = determine_scene("neutral", 0, "你好")
        assert scene == "casual"

    def test_get_scene_additions(self):
        from core.personality import get_scene_additions
        additions = get_scene_additions("confiding")
        assert "倾诉" in additions
        assert "倾听" in additions

    def test_get_scene_additions_empty(self):
        from core.personality import get_scene_additions
        additions = get_scene_additions("invalid_scene")
        assert additions == ""

    def test_scene_profiles_exist(self):
        from core.personality import SCENE_PROFILES
        assert "casual" in SCENE_PROFILES
        assert "confiding" in SCENE_PROFILES
        assert "sharing" in SCENE_PROFILES
        assert "discussion" in SCENE_PROFILES
        for name, profile in SCENE_PROFILES.items():
            assert 0.0 <= profile.warmth <= 1.0
            assert 0.0 <= profile.verbosity <= 1.0
