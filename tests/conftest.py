"""
知屿 (Zhiyu) 测试共享 fixtures

提供 mock LLM、临时数据库、领域配置等可复用的测试组件。
"""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest


# ── Mock LLM ───────────────────────────────────────


@pytest.fixture
def mock_llm():
    """返回带有 generate / generate_messages_stream / get_embedding 的 MagicMock。"""
    llm = MagicMock()
    llm.generate.return_value = '{"emotion": "neutral", "intensity": 0.1}'
    llm.generate_messages.return_value = "mock response"
    llm.get_embedding.return_value = [0.1] * 1024
    # 流式生成返回单个 chunk
    llm.generate_messages_stream.return_value = iter(["mock chunk"])
    return llm


# ── 临时路径 ───────────────────────────────────────


@pytest.fixture
def temp_db_path(tmp_path):
    """创建临时 SQLite 数据库路径。"""
    return str(tmp_path / "test.db")


@pytest.fixture
def temp_chroma_dir(tmp_path):
    """创建临时 ChromaDB 持久化目录。"""
    d = tmp_path / "chroma_data"
    d.mkdir(exist_ok=True)
    return str(d)


# ── 领域配置 ───────────────────────────────────────


@pytest.fixture
def memory_config():
    """返回默认 MemoryConfig。"""
    from configs.memory_config import MemoryConfig
    return MemoryConfig()


@pytest.fixture
def file_config():
    """返回默认 FileConfig。"""
    from configs.file_config import FileConfig
    return FileConfig()


@pytest.fixture
def llm_config():
    """返回默认 LLMConfig。"""
    from configs.llm_config import LLMConfig
    return LLMConfig()


# ── Pipeline ───────────────────────────────────────


@pytest.fixture
def pipeline_ctx():
    """返回空的 PipelineContext。"""
    from core.pipeline import PipelineContext
    return PipelineContext(user_input="test message", user_id="test_user")


# ── 简易设置 mock ──────────────────────────────────


@pytest.fixture
def mock_settings():
    """返回带有常用配置属性的 mock Settings。"""
    s = MagicMock()
    s.system_prompt_token_budget = 500
    s.short_term_token_budget = 4000
    s.long_term_token_budget = 2000
    s.user_input_token_budget = 1000
    s.file_content_token_budget = 6000
    s.file_content_max_chars = 8000
    s.file_followup_sticky_rounds = 6
    s.file_grounding_top_k = 6
    s.file_grounding_min_evidence = 2
    s.file_grounding_quote_max_chars = 120
    s.short_term_max_rounds = 20
    s.chroma_top_k = 10
    s.chroma_similarity_threshold = 0.85
    s.chroma_persist_dir = "data/chroma_data"
    s.write_every_n_rounds = 5
    s.importance_threshold = 0.5
    s.temperature = 0.7
    s.timeout = 30
    s.max_retries = 3
    s.deepseek_api_key = "test-key"
    s.base_url = "https://api.deepseek.com"
    s.model_name = "deepseek-chat"
    s.embedding_api_key = ""
    s.embedding_base_url = "https://api.siliconflow.cn/v1"
    s.embedding_model_name = "text-embedding-v3"
    s.llm_provider = "deepseek"
    s.db_path = "data/zhiyu.db"
    s.api_access_token = ""
    s.proactive_enabled = True
    s.proactive_daily_llm_limit = 5
    s.proactive_message_cooldown_minutes = 60
    s.proactive_quiet_hours_start = 23
    s.proactive_quiet_hours_end = 7
    s.proactive_token_budget = 300
    s.proactive_retry_max_attempts = 3
    s.proactive_retry_base_seconds = 2
    s.proactive_recovery_cron = "*/10 * * * *"
    s.proactive_greeting_cron = "*/30 * * * *"
    s.proactive_stale_cron = "0 */6 * * *"
    s.proactive_emotion_care_cron = "*/45 * * * *"
    s.proactive_milestone_cron = "15 */12 * * *"
    s.proactive_anniversary_cron = "30 9 * * *"
    s.proactive_recall_cron = "0 11 * * *"
    s.proactive_curiosity_cron = "0 */4 * * *"
    s.proactive_info_share_cron = "0 8,19 * * *"
    s.proactive_weather_location = "Beijing"
    s.proactive_webhook_url = ""
    s.proactive_webhook_timeout_seconds = 10
    return s
