# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestConversationStore:
    """ConversationStore 单元测试。"""

    def _get_store(self):
        """创建测试用的 ConversationStore（使用内存 SQLite）。"""
        from memory.conversation import ConversationStore
        store = ConversationStore(":memory:")
        return store

    def test_create_and_list_conversations(self):
        store = self._get_store()
        id1 = store.create_conversation("test-conv-1")
        id2 = store.create_conversation("test-conv-2")
        assert id1 != id2

        convs = store.list_conversations()
        assert len(convs) == 2
        titles = {c["title"] for c in convs}
        assert titles == {"test-conv-1", "test-conv-2"}

    def test_add_and_get_messages(self):
        store = self._get_store()
        conv_id = store.create_conversation("test")
        store.add_message(conv_id, "user", "hello")
        store.add_message(conv_id, "assistant", "hi!")

        msgs = store.get_messages(conv_id)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[0]["content"] == "hello"
        assert msgs[1]["role"] == "assistant"

    def test_total_conversations(self):
        store = self._get_store()
        assert store.total_conversations == 0
        store.create_conversation("a")
        store.create_conversation("b")
        assert store.total_conversations == 2

    def test_delete_conversation(self):
        store = self._get_store()
        conv_id = store.create_conversation("to-delete")
        store.add_message(conv_id, "user", "test")
        assert store.total_conversations == 1

        result = store.delete_conversation(conv_id)
        assert result is True
        assert store.total_conversations == 0
        assert store.get_messages(conv_id) == []
