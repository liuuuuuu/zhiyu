"""记忆纠错测试。

覆盖 MemoryCorrector 的：
- 纠错意图检测（关键词匹配 + LLM 确认）
- 纠错内容提取（JSON 解析）
- 纠错执行（update/delete/uncertain）
- add_correction_log 记录
"""

import json
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def mock_llm():
    mock = MagicMock()
    mock.generate.return_value = ""
    return mock


@pytest.fixture
def mock_long_term():
    mock = MagicMock()
    mock.update_content.return_value = None
    mock.delete_by_id.return_value = True
    mock.add_correction_log.return_value = None
    return mock


@pytest.fixture
def corrector(mock_llm, mock_long_term):
    from memory.correction import MemoryCorrector
    return MemoryCorrector(mock_llm, mock_long_term)


class TestCorrectionIntentDetection:
    """纠错意图检测测试。"""

    def test_keyword_hit_basic(self, corrector, mock_llm):
        """基本关键词命中（需要 LLM 确认）。"""
        mock_llm.generate.return_value = "yes"
        assert corrector.detect_correction_intent("你记错了，我住在上海不是北京")

    def test_keyword_hit_negative(self, corrector, mock_llm):
        """明确否定（需要 LLM 确认）。"""
        mock_llm.generate.return_value = "yes"
        assert corrector.detect_correction_intent("不对不对，是昨天不是前天")

    def test_keyword_hit_didnt_say(self, corrector, mock_llm):
        """我没说过（需要 LLM 确认）。"""
        mock_llm.generate.return_value = "yes"
        assert corrector.detect_correction_intent("我没说过我喜欢蓝色")

    def test_keyword_miss_normal_chat(self, corrector):
        """正常闲聊不触发。"""
        assert not corrector.detect_correction_intent("今天天气真好啊")

    def test_keyword_miss_new_info(self, corrector):
        """分享新信息不触发。"""
        assert not corrector.detect_correction_intent("我刚搬到上海了")

    def test_llm_confirms(self, corrector, mock_llm):
        """LLM 确认触发。"""
        mock_llm.generate.return_value = "yes"
        assert corrector.detect_correction_intent("你说错了")

    def test_llm_rejects(self, corrector, mock_llm):
        """LLM 否认不触发。"""
        mock_llm.generate.return_value = "no"
        assert not corrector.detect_correction_intent("你说错了")

    def test_llm_failure_fallback_to_keyword(self, corrector, mock_llm):
        """LLM 失败时降级到关键词匹配。"""
        mock_llm.generate.side_effect = Exception("LLM 不可用")
        # 有关键词 → 降级后返回 True
        assert corrector.detect_correction_intent("你记错了")


class TestCorrectionExtraction:
    """纠错内容提取测试。"""

    def _make_recalled(self, memory_id="mem_001", content="user likes cats"):
        """创建一个模拟的 RecalledMemory 对象，无需导入 memory.models（避免 sqlmodel 依赖）。"""
        from dataclasses import dataclass
        @dataclass
        class FakeRecalledMemory:
            memory_id: str
            content_preview: str
            category: str
            score: float
            source: str
        return FakeRecalledMemory(
            memory_id=memory_id,
            content_preview=content[:60],
            category="preference",
            score=0.8,
            source="vector",
        )

    def test_extract_update(self, corrector, mock_llm):
        """提取更新纠错。"""
        recalled = [self._make_recalled()]
        mock_llm.generate.return_value = json.dumps({
            "memory_id": "mem_001",
            "action": "update",
            "old_content": "user likes cats",
            "new_content": "user likes dogs",
        })

        result = corrector.extract_correction("我其实是喜欢狗的", recalled)
        assert result.memory_id == "mem_001"
        assert result.action == "update"
        assert result.new_content == "user likes dogs"

    def test_extract_delete(self, corrector, mock_llm):
        """提取删除纠错。"""
        recalled = [self._make_recalled()]
        mock_llm.generate.return_value = json.dumps({
            "memory_id": "mem_001",
            "action": "delete",
            "old_content": "user likes cats",
            "new_content": "",
        })

        result = corrector.extract_correction("我从来没说过这个", recalled)
        assert result.memory_id == "mem_001"
        assert result.action == "delete"

    def test_extract_uncertain(self, corrector, mock_llm):
        """提取不确定纠错。"""
        recalled = [self._make_recalled()]
        mock_llm.generate.return_value = json.dumps({
            "memory_id": "",
            "action": "uncertain",
            "old_content": "",
            "new_content": "",
        })

        result = corrector.extract_correction("记不清了", recalled)
        assert result.action == "uncertain"

    def test_extract_empty_recalled(self, corrector):
        """无召回记忆时返回 uncertain。"""
        result = corrector.extract_correction("你记错了", [])
        assert result.action == "uncertain"

    def test_extract_llm_failure(self, corrector, mock_llm):
        """LLM 失败返回 uncertain。"""
        mock_llm.generate.side_effect = Exception("LLM 不可用")
        result = corrector.extract_correction("你记错了", [self._make_recalled()])
        assert result.action == "uncertain"

    def test_extract_json_wrapped_in_codeblock(self, corrector, mock_llm):
        """JSON 被 ```json 包裹时仍能解析。"""
        recalled = [self._make_recalled()]
        mock_llm.generate.return_value = '```json\n{"memory_id": "mem_001", "action": "update", "old_content": "user likes cats", "new_content": "user likes dogs"}\n```'

        result = corrector.extract_correction("其实是狗", recalled)
        assert result.memory_id == "mem_001"
        assert result.action == "update"

    def test_extract_invalid_memory_id(self, corrector, mock_llm):
        """无效 memory_id 返回 uncertain。"""
        recalled = [self._make_recalled()]
        mock_llm.generate.return_value = json.dumps({
            "memory_id": "nonexistent_id",
            "action": "update",
            "old_content": "",
            "new_content": "new info",
        })

        result = corrector.extract_correction("改一下", recalled)
        assert result.action == "uncertain"


class TestCorrectionApply:
    """纠错执行测试。"""

    def test_apply_update(self, corrector, mock_long_term, mock_llm):
        """执行更新纠错。"""
        from memory.correction import CorrectionResult
        correction = CorrectionResult(
            memory_id="mem_001",
            old_content="old",
            new_content="new",
            action="update",
        )
        assert corrector.apply_correction(correction)
        mock_long_term.update_content.assert_called_once_with("mem_001", "new")
        mock_long_term.add_correction_log.assert_called_once()

    def test_apply_delete(self, corrector, mock_long_term, mock_llm):
        """执行删除纠错。"""
        from memory.correction import CorrectionResult
        correction = CorrectionResult(
            memory_id="mem_001",
            old_content="old",
            new_content="[已删除]",
            action="delete",
        )
        assert corrector.apply_correction(correction)
        mock_long_term.delete_by_id.assert_called_once_with("mem_001")
        mock_long_term.add_correction_log.assert_called_once()

    def test_apply_uncertain_skipped(self, corrector, mock_long_term, mock_llm):
        """uncertain 不执行任何操作。"""
        from memory.correction import CorrectionResult
        correction = CorrectionResult(
            memory_id="",
            old_content="",
            new_content="",
            action="uncertain",
        )
        assert not corrector.apply_correction(correction)
        mock_long_term.update_content.assert_not_called()
        mock_long_term.delete_by_id.assert_not_called()
