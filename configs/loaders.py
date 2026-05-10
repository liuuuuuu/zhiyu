"""
配置加载器

从 legacy Settings 对象和 .env 文件加载领域配置。
支持渐进迁移：旧代码继续用 Settings，新代码用领域配置。
"""

from __future__ import annotations

from typing import Any

from configs.llm_config import LLMConfig
from configs.embedding_config import EmbeddingConfig
from configs.memory_config import MemoryConfig
from configs.file_config import FileConfig
from configs.proactive_config import ProactiveConfig


def load_llm_config(settings: Any) -> LLMConfig:
    """从 legacy Settings 加载 LLM 配置。"""
    return LLMConfig(
        provider=getattr(settings, "llm_provider", "deepseek"),
        api_key=getattr(settings, "deepseek_api_key", ""),
        base_url=getattr(settings, "base_url", "https://api.deepseek.com"),
        model_name=getattr(settings, "model_name", "deepseek-chat"),
        temperature=getattr(settings, "temperature", 0.7),
        max_retries=getattr(settings, "max_retries", 3),
        timeout=getattr(settings, "timeout", 30),
    )


def load_embedding_config(settings: Any) -> EmbeddingConfig:
    """从 legacy Settings 加载 Embedding 配置。"""
    return EmbeddingConfig(
        api_key=getattr(settings, "embedding_api_key", ""),
        base_url=getattr(settings, "embedding_base_url", ""),
        model_name=getattr(settings, "embedding_model_name", "text-embedding-v3"),
    )


def load_memory_config(settings: Any) -> MemoryConfig:
    """从 legacy Settings 加载记忆系统配置。"""
    return MemoryConfig(
        db_path=getattr(settings, "db_path", "data/zhiyu.db"),
        chroma_persist_dir=getattr(settings, "chroma_persist_dir", "data/chroma_data"),
        short_term_max_rounds=getattr(settings, "short_term_max_rounds", 20),
        long_term_token_budget=getattr(settings, "long_term_token_budget", 2000),
        chroma_top_k=getattr(settings, "chroma_top_k", 10),
        chroma_similarity_threshold=getattr(settings, "chroma_similarity_threshold", 0.85),
        system_prompt_token_budget=getattr(settings, "system_prompt_token_budget", 500),
        short_term_token_budget=getattr(settings, "short_term_token_budget", 4000),
        user_input_token_budget=getattr(settings, "user_input_token_budget", 1000),
        write_every_n_rounds=getattr(settings, "write_every_n_rounds", 5),
        importance_threshold=getattr(settings, "importance_threshold", 0.5),
    )


def load_file_config(settings: Any) -> FileConfig:
    """从 legacy Settings 加载文件配置。"""
    return FileConfig(
        max_file_size_mb=getattr(settings, "max_file_size_mb", 10),
        file_content_max_chars=getattr(settings, "file_content_max_chars", 8000),
        file_content_token_budget=getattr(settings, "file_content_token_budget", 6000),
        file_followup_sticky_rounds=getattr(settings, "file_followup_sticky_rounds", 6),
        file_grounding_top_k=getattr(settings, "file_grounding_top_k", 6),
        file_grounding_min_evidence=getattr(settings, "file_grounding_min_evidence", 2),
        file_grounding_quote_max_chars=getattr(settings, "file_grounding_quote_max_chars", 120),
    )


def load_proactive_config(settings: Any) -> ProactiveConfig:
    """从 legacy Settings 加载主动消息配置。"""
    return ProactiveConfig(
        enabled=getattr(settings, "proactive_enabled", True),
        quiet_hours_start=getattr(settings, "proactive_quiet_hours_start", 23),
        quiet_hours_end=getattr(settings, "proactive_quiet_hours_end", 7),
        daily_llm_limit=getattr(settings, "proactive_daily_llm_limit", 5),
        message_cooldown_minutes=getattr(settings, "proactive_message_cooldown_minutes", 60),
        token_budget=getattr(settings, "proactive_token_budget", 300),
        retry_max_attempts=getattr(settings, "proactive_retry_max_attempts", 3),
        retry_base_seconds=getattr(settings, "proactive_retry_base_seconds", 2),
        recovery_cron=getattr(settings, "proactive_recovery_cron", "*/10 * * * *"),
        greeting_cron=getattr(settings, "proactive_greeting_cron", "*/30 * * * *"),
        stale_cron=getattr(settings, "proactive_stale_cron", "0 */6 * * *"),
        emotion_care_cron=getattr(settings, "proactive_emotion_care_cron", "*/45 * * * *"),
        milestone_cron=getattr(settings, "proactive_milestone_cron", "15 */12 * * *"),
        anniversary_cron=getattr(settings, "proactive_anniversary_cron", "30 9 * * *"),
        recall_cron=getattr(settings, "proactive_recall_cron", "0 11 * * *"),
        curiosity_cron=getattr(settings, "proactive_curiosity_cron", "0 */4 * * *"),
        info_share_cron=getattr(settings, "proactive_info_share_cron", "0 8,19 * * *"),
        weather_location=getattr(settings, "proactive_weather_location", "Beijing"),
        webhook_url=getattr(settings, "proactive_webhook_url", ""),
        webhook_timeout_seconds=getattr(settings, "proactive_webhook_timeout_seconds", 10),
    )


def load_all_configs(settings: Any) -> dict:
    """一次性加载所有领域配置。

    Returns:
        dict with keys: llm, embedding, memory, file, proactive
    """
    return {
        "llm": load_llm_config(settings),
        "embedding": load_embedding_config(settings),
        "memory": load_memory_config(settings),
        "file": load_file_config(settings),
        "proactive": load_proactive_config(settings),
    }
