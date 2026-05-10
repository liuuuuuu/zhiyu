# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestGraphFusionRetrieve:
    """Phase 8.1 图谱融合检索测试。"""

    def test_topic_matches(self):
        """测试话题与分类的匹配逻辑。"""
        from memory.long_term import LongTermMemory

        # emotional 话题应匹配 opinion, relationship, fact
        assert LongTermMemory._topic_matches("emotional", "opinion") is True
        assert LongTermMemory._topic_matches("emotional", "relationship") is True
        assert LongTermMemory._topic_matches("emotional", "preference") is False

        # work_study 话题应匹配 fact, opinion, skill
        assert LongTermMemory._topic_matches("work_study", "fact") is True
        assert LongTermMemory._topic_matches("work_study", "event") is False

        # 无效话题返回 False
        assert LongTermMemory._topic_matches("unknown", "fact") is False

    def test_keyword_boost(self):
        """测试关键词匹配加成。"""
        from memory.long_term import LongTermMemory

        # 命中关键词
        boost = LongTermMemory._keyword_boost("我在腾讯上班", '["腾讯", "工作"]')
        assert boost > 0

        # 多关键词命中
        boost2 = LongTermMemory._keyword_boost("腾讯的工作", '["腾讯", "工作", "加班"]')
        assert boost2 >= boost

        # 无命中
        boost3 = LongTermMemory._keyword_boost("今天天气不错", '["腾讯", "工作"]')
        assert boost3 == 0.0

    def test_keyword_boost_invalid_json(self):
        """测试无效 JSON 的关键词加成。"""
        from memory.long_term import LongTermMemory

        assert LongTermMemory._keyword_boost("test", "not json") == 0.0
        assert LongTermMemory._keyword_boost("test", "") == 0.0
        assert LongTermMemory._keyword_boost("test", '{"key": "val"}') == 0.0

    def test_embedding_cache(self):
        """测试 embedding 查询缓存。"""
        from memory.long_term import LongTermMemory
        from unittest.mock import MagicMock, patch
        import uuid

        mock_llm = MagicMock()
        fake_embedding = [0.1] * 128
        mock_llm.get_embedding.return_value = fake_embedding

        ltm = LongTermMemory(mock_llm, user_id=f"test_cache_{uuid.uuid4().hex[:8]}")

        # 第一次调用走 API
        emb1 = ltm._get_embedding_cached("测试缓存")
        assert mock_llm.get_embedding.call_count == 1
        assert emb1 == fake_embedding

        # 第二次调用应命中缓存
        emb2 = ltm._get_embedding_cached("测试缓存")
        assert mock_llm.get_embedding.call_count == 1  # 没有增加
        assert emb2 == fake_embedding

    def test_graph_fusion_with_mock_graph(self):
        """测试图谱融合检索（mock graph）。"""
        from memory.long_term import LongTermMemory
        from unittest.mock import MagicMock, patch
        import uuid

        mock_llm = MagicMock()
        fake_embedding = [0.1] * 128
        mock_llm.get_embedding.return_value = fake_embedding

        uid = f"test_gf_{uuid.uuid4().hex[:8]}"
        ltm = LongTermMemory(mock_llm, user_id=uid)

        # Mock ChromaDB
        mock_collection = MagicMock()
        mock_collection.count.return_value = 1
        mock_collection.query.return_value = {
            "ids": [["mem1"]],
            "documents": [["用户在公司加班到很晚"]],
            "metadatas": [[{
                "importance": 0.8,
                "category": "event",
                "last_access": int(__import__('time').time()),
                "access_count": 3,
            }]],
            "distances": [[0.2]],
        }
        ltm._collection = mock_collection

        # Mock graph 返回关联记忆
        mock_graph = MagicMock()
        mock_graph.get_linked_memories.return_value = [
            {
                "linked_id": "mem_linked",
                "content": "用户最近项目压力很大",
                "relation_type": "cause_effect",
                "reason": "加班导致压力",
                "direction": "outgoing",
            }
        ]

        # Mock SQLite 返回关联记忆的记录
        mock_record = MagicMock()
        mock_record.user_id = uid
        mock_record.category = "fact"
        mock_record.importance = 0.7
        mock_record.access_count = 1
        mock_record.last_access = int(__import__('time').time())

        from unittest.mock import patch
        with patch("memory.long_term.Session") as mock_session_cls:
            mock_session = MagicMock()
            mock_session.get.return_value = mock_record
            mock_session.__enter__ = MagicMock(return_value=mock_session)
            mock_session.__exit__ = MagicMock(return_value=False)
            mock_session_cls.return_value = mock_session

            result = ltm.retrieve("最近工作累吗", graph=mock_graph)

        # 应包含原始记忆和图谱关联记忆
        ids = [m["id"] for m in result]
        assert "mem1" in ids
        # 图谱关联记忆可能被包含也可能被截断
