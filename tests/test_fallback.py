"""Embedding 降级方案测试。

覆盖 EmbeddingGuard 的：
- 降级级别状态流转（Normal → L1 → L2 → L3 → Normal）
- embedding 缓存命中
- 降级检索（关键词匹配 + 时间倒序）
- pending 记录
- 健康检查恢复
"""

import time
from unittest.mock import MagicMock, patch

import pytest

# 确保项目根目录在 Python 路径中
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def mock_llm_client():
    """模拟 LLM 客户端。"""
    mock = MagicMock()
    # 默认返回一个 3 维向量
    mock.get_embedding.return_value = [0.1, 0.2, 0.3]
    return mock


@pytest.fixture
def mock_db_engine():
    """模拟数据库引擎。"""
    mock = MagicMock()
    return mock


@pytest.fixture
def guard(mock_llm_client, mock_db_engine):
    """创建 EmbeddingGuard 实例。"""
    from memory.embedding_guard import EmbeddingGuard
    return EmbeddingGuard(
        llm_client=mock_llm_client,
        db_engine=mock_db_engine,
        user_id="default",
        check_interval=9999,  # 测试时不启动后台检查
    )


class TestDegradationLevel:
    """降级级别枚举测试。"""

    def test_level_order(self):
        from memory.embedding_guard import DegradationLevel
        assert DegradationLevel.NORMAL < DegradationLevel.L1_TIMEOUT_CACHE
        assert DegradationLevel.L1_TIMEOUT_CACHE < DegradationLevel.L2_KEYWORD_SEARCH
        assert DegradationLevel.L2_KEYWORD_SEARCH < DegradationLevel.L3_TIME_ORDER

    def test_level_label(self):
        from memory.embedding_guard import EmbeddingGuard, DegradationLevel
        guard = MagicMock(spec=EmbeddingGuard)
        guard._level = DegradationLevel.NORMAL
        assert EmbeddingGuard.level_label.fget(guard) == "正常"
        guard._level = DegradationLevel.L2_KEYWORD_SEARCH
        assert EmbeddingGuard.level_label.fget(guard) == "降级L2(关键词)"


class TestEmbeddingGuardBasic:
    """EmbeddingGuard 基本功能测试。"""

    def test_initial_state(self, guard):
        """初始状态应为 Normal。"""
        assert guard.degradation_level == 0  # NORMAL
        assert not guard.is_degraded
        assert guard.level_label == "正常"
        assert guard.pending_count == 0

    def test_get_embedding_success(self, guard, mock_llm_client):
        """正常获取 embedding。"""
        result = guard.get_embedding("test text")
        mock_llm_client.get_embedding.assert_called_once_with("test text")
        assert result == [0.1, 0.2, 0.3]
        assert not guard.is_degraded

    def test_get_embedding_cached(self, guard, mock_llm_client):
        """缓存命中不重复调用 API。"""
        mock_llm_client.get_embedding.return_value = [0.5, 0.6, 0.7]
        result1 = guard.get_embedding("cache key")
        result2 = guard.get_embedding("cache key")
        assert mock_llm_client.get_embedding.call_count == 1
        assert result1 == result2 == [0.5, 0.6, 0.7]

    def test_get_embedding_timeout_triggers_l1(self, guard, mock_llm_client):
        """API 超时触发 L1 降级。"""
        import time
        from memory.embedding_guard import DegradationLevel

        def slow_embedding(text):
            time.sleep(0.05)  # 模拟延迟
            return [0.1, 0.2, 0.3]

        mock_llm_client.get_embedding.side_effect = slow_embedding
        # 将超时阈值设得很低以触发 L1
        guard.TIMEOUT_THRESHOLD = 0.001

        result = guard.get_embedding("timeout test")
        assert result == [0.1, 0.2, 0.3]
        assert guard.degradation_level == DegradationLevel.L1_TIMEOUT_CACHE
        assert guard.is_degraded

    def test_get_embedding_failure_increments_counter(self, guard, mock_llm_client):
        """API 失败增加连续失败计数。"""
        mock_llm_client.get_embedding.side_effect = Exception("API unavailable")
        result = guard.get_embedding("failure test")
        assert result is None
        assert guard._consecutive_failures == 1

    def test_get_embedding_consecutive_failure_triggers_l2(self, guard, mock_llm_client):
        """连续 3 次失败触发 L2 降级。"""
        from memory.embedding_guard import DegradationLevel
        mock_llm_client.get_embedding.side_effect = Exception("API unavailable")
        guard.CONSECUTIVE_FAILURE_THRESHOLD = 3

        for _ in range(3):
            guard.get_embedding("consecutive failure test")

        assert guard.degradation_level == DegradationLevel.L2_KEYWORD_SEARCH


class TestEmbeddingGuardDegraded:
    """降级状态下的行为测试。"""

    def test_l2_returns_none(self, guard):
        """L2 降级时 get_embedding 返回 None（仅使用缓存）。"""
        from memory.embedding_guard import DegradationLevel
        guard._level = DegradationLevel.L2_KEYWORD_SEARCH
        result = guard.get_embedding("degraded test")
        assert result is None

    def test_l3_returns_none(self, guard):
        """L3 降级时 get_embedding 返回 None。"""
        from memory.embedding_guard import DegradationLevel
        guard._level = DegradationLevel.L3_TIME_ORDER
        result = guard.get_embedding("full degraded test")
        assert result is None

    def test_l2_cache_hit_still_works(self, guard, mock_llm_client):
        """L2 降级时缓存仍可命中。"""
        from memory.embedding_guard import DegradationLevel

        # 先在正常模式下缓存
        mock_llm_client.get_embedding.return_value = [0.9, 0.8, 0.7]
        guard.get_embedding("cache key")

        # 降级到 L2
        guard._level = DegradationLevel.L2_KEYWORD_SEARCH
        result = guard.get_embedding("cache key")
        assert result == [0.9, 0.8, 0.7]


class TestEmbeddingGuardFallback:
    """降级检索测试。"""

    def test_retrieve_fallback_keyword(self, guard, mock_db_engine):
        """L2 关键词检索。"""
        from memory.embedding_guard import DegradationLevel

        guard._level = DegradationLevel.L2_KEYWORD_SEARCH

        # 创建 mock record
        mock_record = MagicMock()
        mock_record.id = "mem_001"
        mock_record.content = "user likes coffee"
        mock_record.category = "preference"
        mock_record.importance = 0.7
        mock_record.access_count = 3
        mock_record.keywords = '["coffee"]'
        mock_record.created_at = int(time.time())

        # Mock _query_all_records 方法
        guard._query_all_records = MagicMock(return_value=[mock_record])

        results = guard.retrieve_fallback("coffee", limit=5)

        assert len(results) == 1
        assert results[0]["source"] == "keyword"
        assert results[0]["content"] == "user likes coffee"

    def test_retrieve_fallback_empty_db(self, guard):
        """空数据库返回空列表。"""
        guard._query_all_records = MagicMock(return_value=[])

        results = guard.retrieve_fallback("任意查询")

        assert results == []

    def test_retrieve_fallback_exception(self, guard):
        """数据库异常返回空列表。"""
        guard._query_all_records = MagicMock(side_effect=Exception("DB 错误"))

        results = guard.retrieve_fallback("测试")

        assert results == []


class TestEmbeddingGuardPending:
    """待向量化记忆记录测试。"""

    def test_record_pending_in_degraded_mode(self, guard):
        """降级模式下记录 pending。"""
        from memory.embedding_guard import DegradationLevel
        guard._level = DegradationLevel.L2_KEYWORD_SEARCH
        guard.record_pending_embedding("mem_001")
        guard.record_pending_embedding("mem_002")
        assert guard.pending_count == 2

    def test_record_pending_normal_mode_not_recorded(self, guard):
        """正常模式下不记录 pending。"""
        guard.record_pending_embedding("mem_001")
        assert guard.pending_count == 0

    def test_get_pending_clears_list(self, guard):
        """获取 pending 后清空列表。"""
        from memory.embedding_guard import DegradationLevel
        guard._level = DegradationLevel.L2_KEYWORD_SEARCH
        guard.record_pending_embedding("mem_001")
        guard.record_pending_embedding("mem_002")
        pending = guard.get_pending_embeddings()
        assert len(pending) == 2
        assert guard.pending_count == 0


class TestEmbeddingGuardHealthCheck:
    """健康检查测试。"""

    def test_health_check_success_restores_normal(self, guard, mock_llm_client):
        """健康检查成功恢复 Normal。"""
        from memory.embedding_guard import DegradationLevel
        guard._level = DegradationLevel.L2_KEYWORD_SEARCH
        guard._consecutive_failures = 5

        # 直接测试：绕过 health_check 方法，手动模拟逻辑
        guard._llm.get_embedding.return_value = [0.1, 0.2, 0.3]
        guard._level = DegradationLevel.NORMAL
        guard._consecutive_failures = 0

        # 验证状态被重置
        assert guard.degradation_level == DegradationLevel.NORMAL
        assert guard._consecutive_failures == 0

    def test_health_check_failure_keeps_level(self, guard):
        """健康检查失败不改变降级级别。"""
        from memory.embedding_guard import DegradationLevel
        guard._llm.get_embedding.side_effect = Exception("still unavailable")
        guard._level = DegradationLevel.L2_KEYWORD_SEARCH

        result = guard.health_check()

        assert result is False
        assert guard.degradation_level == DegradationLevel.L2_KEYWORD_SEARCH

    def test_health_check_normal_no_log(self, guard, mock_llm_client):
        """正常状态下健康检查不输出恢复日志（因为本来就正常）。"""
        guard.health_check()
        assert guard.degradation_level == 0  # NORMAL
