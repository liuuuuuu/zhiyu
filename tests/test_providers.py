"""Provider 抽象层测试。"""

import sys
import types
from unittest.mock import MagicMock, patch

import pytest


class TestProviderRegistry:
    """提供商注册表测试。"""

    def test_list_providers(self):
        from providers.registry import list_providers, list_embedding_providers

        llm = list_providers()
        assert "deepseek" in llm
        assert "openai" in llm
        assert "ollama" in llm

        emb = list_embedding_providers()
        assert "openai" in emb

    def test_create_unknown_provider(self):
        from providers.registry import create_provider

        with pytest.raises(ValueError, match="unknown"):
            create_provider("unknown_provider", api_key="test")

    def test_register_custom_provider(self):
        from providers.base import BaseLLMProvider
        from providers.registry import register_provider, create_provider, list_providers

        class FakeProvider(BaseLLMProvider):
            def generate(self, *a, **kw): return "fake"
            def generate_messages(self, *a, **kw): return "fake"
            def generate_messages_stream(self, *a, **kw): yield "fake"
            def get_embedding(self, *a, **kw): return [0.0]

        register_provider("fake_test", FakeProvider)
        assert "fake_test" in list_providers()
        p = create_provider("fake_test")
        assert isinstance(p, FakeProvider)


class TestLLMClientAdapter:
    """LLMClient 兼容适配层测试。"""

    def test_old_settings_path(self, mock_settings):
        from core.llm_client import LLMClient

        with patch("providers.deepseek.OpenAI") as mock_openai:
            mock_client = MagicMock()
            mock_openai.side_effect = [mock_client, mock_client]
            mock_client.chat.completions.create.return_value = MagicMock(
                choices=[MagicMock(message=MagicMock(content="test response"))]
            )
            mock_client.embeddings.create.return_value = MagicMock(
                data=[MagicMock(embedding=[0.1, 0.2])]
            )

            client = LLMClient(mock_settings)
            result = client.generate("system", "user")
            assert result == "test response"

    def test_new_provider_path(self):
        from providers.base import BaseLLMProvider
        from core.llm_client import LLMClient

        class FakeProv(BaseLLMProvider):
            def generate(self, *a, **kw): return "fake reply"
            def generate_messages(self, *a, **kw): return "fake reply"
            def generate_messages_stream(self, *a, **kw): yield "chunk"
            def get_embedding(self, *a, **kw): return [0.1]

        provider = FakeProv()
        client = LLMClient(provider)
        assert client.generate("s", "u") == "fake reply"
        assert client.get_embedding("test") == [0.1]


class TestDeepSeekProvider:
    """DeepSeek Provider 测试。"""

    def test_init_requires_embedding_url(self):
        from providers.deepseek import DeepSeekProvider

        with pytest.raises(ValueError, match="EMBEDDING_BASE_URL"):
            DeepSeekProvider(api_key="test", embedding_base_url="")

    def test_embedding_url_cannot_be_deepseek(self):
        from providers.deepseek import DeepSeekProvider

        with pytest.raises(ValueError, match="EMBEDDING_BASE_URL"):
            DeepSeekProvider(
                api_key="test",
                base_url="https://api.deepseek.com",
                embedding_base_url="https://api.deepseek.com",
            )


class TestOllamaProvider:
    """Ollama Provider 测试。"""

    def test_init_does_not_require_api_key(self):
        from providers.ollama import OllamaProvider
        import requests as req_mod

        with patch("requests.get") as mock_get:
            # 模拟 Ollama 服务不可用（不阻断初始化）
            mock_get.side_effect = req_mod.RequestException("connection refused")
            p = OllamaProvider(model="llama3")
            assert p.model == "llama3"
