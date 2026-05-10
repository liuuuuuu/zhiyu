# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestExperienceImprovements:
    """Phase 8.5 体验改进测试。"""

    def test_context_builder_graph_linked_annotation(self):
        """测试 context_builder 对图谱关联记忆的标注。"""
        from core.context_builder import ContextBuilder
        from memory.short_term import ShortTermMemory
        from unittest.mock import patch

        stm = ShortTermMemory()
        with patch("core.context_builder.settings") as mock_settings:
            mock_settings.system_prompt_token_budget = 500
            mock_settings.short_term_token_budget = 4000
            mock_settings.long_term_token_budget = 2000

            builder = ContextBuilder(stm)

            memories = [
                {"id": "m1", "content": "普通记忆", "category": "fact", "importance": 0.6},
                {"id": "m2", "content": "关联记忆", "category": "fact", "importance": 0.5, "graph_linked": "m1"},
                {"id": "m3", "content": "重要记忆", "category": "fact", "importance": 0.9},
            ]
            section = builder._build_memory_section(memories)

            assert "普通记忆" in section
            assert "[关联补充]" in section
            assert "重要记忆" in section
            assert "★" in section  # 高重要性标记

    def test_llm_stream_degradation(self):
        """测试 LLM 流式生成的降级处理。"""
        from core.llm_client import LLMClient
        from config import Settings
        from unittest.mock import patch, MagicMock

        settings = Settings(
            deepseek_api_key="test-key",
            base_url="https://api.test.com",
            embedding_base_url="https://emb.test.com",
        )

        with patch("providers.deepseek.OpenAI") as mock_openai_cls:
            mock_client = MagicMock()
            mock_openai_cls.return_value = mock_client
            mock_client.chat.completions.create.side_effect = Exception("网络错误")

            client = LLMClient(settings)
            chunks = list(client.generate_messages_stream([{"role": "user", "content": "test"}]))

            # 应返回降级消息而非异常
            assert len(chunks) > 0
            assert any("不好意思" in c for c in chunks)

    def test_memory_section_importance_tag(self):
        """测试记忆片段的重要性标签。"""
        from core.context_builder import ContextBuilder
        from memory.short_term import ShortTermMemory
        from unittest.mock import patch

        stm = ShortTermMemory()
        with patch("core.context_builder.settings") as mock_settings:
            mock_settings.system_prompt_token_budget = 500
            mock_settings.short_term_token_budget = 4000
            mock_settings.long_term_token_budget = 2000

            builder = ContextBuilder(stm)

            # 高重要性应有 ★
            memories_high = [{"id": "m1", "content": "重要信息", "category": "identity", "importance": 0.9}]
            section_high = builder._build_memory_section(memories_high)
            assert "★" in section_high

            # 低重要性不应有 ★
            memories_low = [{"id": "m2", "content": "普通信息", "category": "fact", "importance": 0.3}]
            section_low = builder._build_memory_section(memories_low)
            assert "★" not in section_low
