"""Embedding 服务配置。"""

from dataclasses import dataclass, field


@dataclass
class EmbeddingConfig:
    """Embedding 服务配置。

    Embedding 服务可能与对话服务分离（如 DeepSeek 对话 + SiliconFlow Embedding）。
    """

    provider: str = "deepseek"
    api_key: str = ""
    base_url: str = ""
    model_name: str = "text-embedding-v3"
    dimension: int = 1024
