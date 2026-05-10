# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestProactiveMessenger:
    """定时主动消息测试。"""

    def test_no_message_for_new_user(self, tmp_path):
        from core.scheduler import ProactiveMessenger
        from unittest.mock import MagicMock

        mock_personality = MagicMock()
        mock_personality.profile.total_interactions = 3
        mock_personality.profile.updated_at = "2026-04-24T10:00:00"
        mock_personality.profile.intimacy = 0.1

        mock_ltm = MagicMock()
        mock_ltm.list_all.return_value = []

        messenger = ProactiveMessenger(mock_personality, mock_ltm)
        # 新用户 (< 10 互动) 不应有久未联系提醒
        result = messenger.check_and_generate()
        assert result is None

    def test_stale_user_reminder(self, tmp_path):
        from core.scheduler import ProactiveMessenger
        from unittest.mock import MagicMock
        from datetime import datetime, timedelta

        mock_personality = MagicMock()
        mock_personality.profile.total_interactions = 15
        mock_personality.profile.updated_at = (datetime.now() - timedelta(days=10)).isoformat()
        mock_personality.profile.intimacy = 0.5

        mock_ltm = MagicMock()
        mock_ltm.list_all.return_value = []

        messenger = ProactiveMessenger(mock_personality, mock_ltm)
        result = messenger.check_and_generate()
        assert result is not None
        assert result["type"] == "stale_reminder"
        assert "天" in result["content"]


# ──────────────────────────────────────────────
#  Phase 7 测试
# ──────────────────────────────────────────────
