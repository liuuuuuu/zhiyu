"""
Provider 抽象基类

定义统一的 LLM 对话生成和文本向量化接口。
所有 Provider 实现必须继承这些基类。
"""

from abc import ABC, abstractmethod
from collections.abc import Generator


class BaseLLMProvider(ABC):
    """LLM 对话生成抽象接口。

    所有 LLM 提供商（DeepSeek、OpenAI、Ollama 等）必须实现此接口。
    """

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        **kwargs,
    ) -> str:
        """调用 LLM 生成回复（兼容旧接口）。

        Args:
            system_prompt: 系统提示词。
            user_prompt: 用户输入。
            temperature: 采样温度。
            **kwargs: 扩展参数（如 task 路由标签）。

        Returns:
            LLM 生成的回复文本。
        """
        ...

    @abstractmethod
    def generate_messages(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        **kwargs,
    ) -> str:
        """使用 messages 数组生成回复。

        Args:
            messages: OpenAI 格式的消息列表。
            temperature: 采样温度。
            **kwargs: 扩展参数。

        Returns:
            LLM 生成的回复文本。
        """
        ...

    @abstractmethod
    def generate_messages_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        **kwargs,
    ) -> Generator[str, None, None]:
        """流式生成回复。

        Args:
            messages: OpenAI 格式的消息列表。
            temperature: 采样温度。
            **kwargs: 扩展参数。

        Yields:
            逐 chunk 的文本片段。
        """
        ...

    @abstractmethod
    def get_embedding(self, text: str) -> list[float]:
        """获取文本的向量表示。

        Args:
            text: 待向量化的文本。

        Returns:
            浮点数列表，维度因模型而异。
        """
        ...


class BaseEmbeddingProvider(ABC):
    """独立的 Embedding 服务抽象接口。

    用于 Embedding 服务与对话服务分离的场景（如 DeepSeek 对话 + SiliconFlow Embedding）。
    对于 Ollama 等同时提供对话和 Embedding 的服务，可直接继承 BaseLLMProvider。
    """

    @abstractmethod
    def get_embedding(self, text: str) -> list[float]:
        """获取文本的向量表示。

        Args:
            text: 待向量化的文本。

        Returns:
            浮点数列表。
        """
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """返回向量维度。"""
        ...
