# -*- coding: utf-8 -*-

import types
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestLLMClient:
    """LLMClient 初始化与配置校验测试。"""

    def test_embedding_base_url_required(self, monkeypatch):
        import sys
        import types

        fake_openai = types.ModuleType("openai")

        class _DummyError(Exception):
            pass

        class _DummyOpenAI:
            def __init__(self, *args, **kwargs):
                self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=lambda *a, **k: None))
                self.embeddings = types.SimpleNamespace(create=lambda *a, **k: None)

        fake_openai.OpenAI = _DummyOpenAI
        fake_openai.APITimeoutError = _DummyError
        fake_openai.APIConnectionError = _DummyError
        fake_openai.RateLimitError = _DummyError
        fake_openai.APIStatusError = _DummyError
        monkeypatch.setitem(sys.modules, "openai", fake_openai)

        from config import Settings
        from core.llm_client import LLMClient

        settings = Settings(
            deepseek_api_key="test-key",
            base_url="https://api.deepseek.com",
            embedding_base_url="",
        )

        with pytest.raises(ValueError, match="EMBEDDING_BASE_URL"):
            LLMClient(settings)