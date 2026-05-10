"""LLM 提供商配置。"""

from dataclasses import dataclass, field


@dataclass
class LLMConfig:
    """LLM 对话生成配置。

    与 config.Settings 中对应的字段完全兼容。
    """

    provider: str = "deepseek"
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model_name: str = "deepseek-chat"
    temperature: float = 0.7
    max_retries: int = 3
    timeout: int = 30
