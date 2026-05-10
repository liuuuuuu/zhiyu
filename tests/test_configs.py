"""领域配置测试。"""

import pytest


class TestLLMConfig:
    def test_defaults(self):
        from configs.llm_config import LLMConfig

        c = LLMConfig()
        assert c.provider == "deepseek"
        assert c.model_name == "deepseek-chat"
        assert c.temperature == 0.7

    def test_custom_values(self):
        from configs.llm_config import LLMConfig

        c = LLMConfig(provider="ollama", model_name="llama3")
        assert c.provider == "ollama"
        assert c.model_name == "llama3"


class TestMemoryConfig:
    def test_defaults(self):
        from configs.memory_config import MemoryConfig

        c = MemoryConfig()
        assert c.short_term_max_rounds == 20
        assert c.chroma_top_k == 10
        assert c.long_term_token_budget == 2000
        assert c.importance_threshold == 0.5


class TestFileConfig:
    def test_defaults(self):
        from configs.file_config import FileConfig

        c = FileConfig()
        assert c.max_file_size_mb == 10
        assert c.file_content_max_chars == 8000
        assert c.file_grounding_top_k == 6


class TestProactiveConfig:
    def test_defaults(self):
        from configs.proactive_config import ProactiveConfig

        c = ProactiveConfig()
        assert c.enabled is True
        assert c.daily_llm_limit == 5
        assert c.message_cooldown_minutes == 60


class TestLoaders:
    """配置加载器测试。"""

    def test_load_memory_config(self, mock_settings):
        from configs.loaders import load_memory_config

        c = load_memory_config(mock_settings)
        assert c.short_term_max_rounds == 20
        assert c.long_term_token_budget == 2000

    def test_load_llm_config(self, mock_settings):
        from configs.loaders import load_llm_config

        c = load_llm_config(mock_settings)
        assert c.model_name == "deepseek-chat"
        assert c.temperature == 0.7

    def test_load_file_config(self, mock_settings):
        from configs.loaders import load_file_config

        c = load_file_config(mock_settings)
        assert c.file_content_max_chars == 8000

    def test_load_proactive_config(self, mock_settings):
        from configs.loaders import load_proactive_config

        c = load_proactive_config(mock_settings)
        assert c.enabled is True
        assert c.daily_llm_limit == 5

    def test_load_all_configs(self, mock_settings):
        from configs.loaders import load_all_configs

        configs = load_all_configs(mock_settings)
        assert "llm" in configs
        assert "memory" in configs
        assert "file" in configs
        assert "proactive" in configs

    def test_load_embedding_config(self, mock_settings):
        from configs.loaders import load_embedding_config

        c = load_embedding_config(mock_settings)
        assert c.model_name == "text-embedding-v3"
