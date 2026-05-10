"""
Provider 注册表

提供 LLM 和 Embedding 提供商的注册、查找和工厂创建功能。
内置提供商在导入时自动注册。
"""

from providers.base import BaseLLMProvider, BaseEmbeddingProvider

# ── 提供商注册表 ──────────────────────────────────

_provider_registry: dict[str, type[BaseLLMProvider]] = {}
_embedding_registry: dict[str, type[BaseEmbeddingProvider]] = {}


def register_provider(name: str, cls: type[BaseLLMProvider]) -> None:
    """注册一个 LLM 提供商。

    Args:
        name: 提供商名称（如 "deepseek", "openai", "ollama"）。
        cls: 提供商类。
    """
    _provider_registry[name] = cls


def register_embedding_provider(name: str, cls: type[BaseEmbeddingProvider]) -> None:
    """注册一个 Embedding 提供商。

    Args:
        name: 提供商名称。
        cls: 提供商类。
    """
    _embedding_registry[name] = cls


def create_provider(name: str, **config) -> BaseLLMProvider:
    """根据名称创建 LLM 提供商实例。

    Args:
        name: 提供商名称。
        **config: 传递给提供商构造函数的参数。

    Returns:
        BaseLLMProvider 实例。

    Raises:
        ValueError: 如果提供商名称未注册。
    """
    if name not in _provider_registry:
        available = list(_provider_registry.keys())
        raise ValueError(f"未知的 LLM 提供商: '{name}'。可用: {available}")
    return _provider_registry[name](**config)


def create_embedding_provider(name: str, **config) -> BaseEmbeddingProvider:
    """根据名称创建 Embedding 提供商实例。

    Args:
        name: 提供商名称。
        **config: 传递给提供商构造函数的参数。

    Returns:
        BaseEmbeddingProvider 实例。

    Raises:
        ValueError: 如果提供商名称未注册。
    """
    if name not in _embedding_registry:
        available = list(_embedding_registry.keys())
        raise ValueError(f"未知的 Embedding 提供商: '{name}'。可用: {available}")
    return _embedding_registry[name](**config)


def list_providers() -> list[str]:
    """列出所有已注册的 LLM 提供商名称。"""
    return list(_provider_registry.keys())


def list_embedding_providers() -> list[str]:
    """列出所有已注册的 Embedding 提供商名称。"""
    return list(_embedding_registry.keys())


# ── 自动注册内置提供商 ────────────────────────────

def _register_builtins():
    """注册所有内置提供商。延迟导入避免循环依赖。"""
    from providers.deepseek import DeepSeekProvider
    from providers.openai import OpenAIProvider, OpenAIEmbeddingProvider
    from providers.ollama import OllamaProvider

    register_provider("deepseek", DeepSeekProvider)
    register_provider("openai", OpenAIProvider)
    register_provider("ollama", OllamaProvider)

    register_embedding_provider("openai", OpenAIEmbeddingProvider)
    # Ollama 同时实现了 BaseLLMProvider + get_embedding，
    # 作为 Embedding 提供商注册时使用同一类（它同时也实现了 embedding 接口）
    register_embedding_provider("ollama", OllamaProvider)  # type: ignore[arg-type]


_register_builtins()
