"""
知屿 (Zhiyu) Provider 抽象层

提供统一的 LLM 和 Embedding 提供商接口，
支持 DeepSeek / OpenAI / Ollama 等多种后端切换。
"""

from providers.base import BaseLLMProvider, BaseEmbeddingProvider
from providers.registry import (
    register_provider,
    register_embedding_provider,
    create_provider,
    create_embedding_provider,
    list_providers,
    list_embedding_providers,
)

__all__ = [
    "BaseLLMProvider",
    "BaseEmbeddingProvider",
    "register_provider",
    "register_embedding_provider",
    "create_provider",
    "create_embedding_provider",
    "list_providers",
    "list_embedding_providers",
]
