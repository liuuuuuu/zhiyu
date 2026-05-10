"""
知屿 (Zhiyu) LLM 客户端模块（兼容适配层）

LLMClient 现在是 BaseLLMProvider 的薄适配器。
内部使用 DeepSeekProvider，保持与旧代码完全兼容。

如需切换提供商，请使用 providers.registry.create_provider()。
"""

import logging
from collections.abc import Generator

from config import Settings
from providers.base import BaseLLMProvider
from providers.retry import retry_with_backoff  # re-export for backward compat

logger = logging.getLogger(__name__)

# 保持 retry_with_backoff 可从此模块导入（向后兼容）
__all__ = ["LLMClient", "retry_with_backoff"]


class LLMClient:
    """统一的 LLM 客户端适配器。

    保持与旧代码完全兼容的接口，内部委托给 BaseLLMProvider。

    Args:
        settings: 全局配置对象（旧路径）。
        provider: 可选的自定义 Provider，若提供则忽略 settings 创建。
    """

    def __init__(self, settings_or_provider):
        """初始化 LLM 客户端。

        Args:
            settings_or_provider: Settings 对象或 BaseLLMProvider 实例。
        """
        if isinstance(settings_or_provider, BaseLLMProvider):
            # 新路径：直接使用注入的 Provider
            self._provider = settings_or_provider
            self._settings = None
        else:
            # 旧路径：从 Settings 创建 DeepSeekProvider
            from providers.deepseek import DeepSeekProvider

            settings = settings_or_provider
            self._settings = settings
            self._provider = DeepSeekProvider(
                api_key=settings.deepseek_api_key,
                base_url=settings.base_url,
                model=settings.model_name,
                embedding_api_key=settings.embedding_api_key,
                embedding_base_url=settings.embedding_base_url,
                embedding_model=settings.embedding_model_name,
                timeout=settings.timeout,
                max_retries=settings.max_retries,
            )

    # ── 委托方法 ──────────────────────────────────

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        task: str | None = None,
    ) -> str:
        return self._provider.generate(system_prompt, user_prompt, temperature, task=task)

    def generate_messages(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        task: str | None = None,
    ) -> str:
        return self._provider.generate_messages(messages, temperature, task=task)

    def generate_messages_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        task: str | None = None,
    ) -> Generator[str, None, None]:
        return self._provider.generate_messages_stream(messages, temperature, task=task)

    def get_embedding(self, text: str) -> list[float]:
        return self._provider.get_embedding(text)

    # ── 属性 ──────────────────────────────────────

    @property
    def provider(self) -> BaseLLMProvider:
        """获取内部 Provider（用于访问 provider 特定功能）。"""
        return self._provider
