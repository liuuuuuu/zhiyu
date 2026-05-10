"""
知屿 (Zhiyu) 分层配置

将 monolithic Settings 拆分为领域独立的配置类，
通过容器注入，逐步消除全局 settings 单例。

每个配置类使用 Python dataclass，保持轻量和可序列化。
"""

from configs.llm_config import LLMConfig
from configs.embedding_config import EmbeddingConfig
from configs.memory_config import MemoryConfig
from configs.file_config import FileConfig
from configs.proactive_config import ProactiveConfig
from configs.loaders import (
    load_llm_config,
    load_embedding_config,
    load_memory_config,
    load_file_config,
    load_proactive_config,
    load_all_configs,
)

__all__ = [
    "LLMConfig",
    "EmbeddingConfig",
    "MemoryConfig",
    "FileConfig",
    "ProactiveConfig",
    "load_llm_config",
    "load_embedding_config",
    "load_memory_config",
    "load_file_config",
    "load_proactive_config",
    "load_all_configs",
]
