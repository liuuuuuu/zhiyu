"""记忆质量评估工具测试。

覆盖 MemoryEvaluator 的：
- 加载测试用例（extraction + retrieval）
- 输入解析与数据结构验证
- 指标计算（精确率/召回率/F1、Recall@K、MRR）
- 报告生成
"""

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EVAL_DATA_DIR = Path(__file__).resolve().parent.parent / "tools" / "eval_data"


class TestLoadExtractionCases:
    """提取用例加载测试。"""

    def test_load_from_file(self):
        """从 JSON 文件加载提取用例。"""
        from tools.eval_memory import MemoryEvaluator
        evaluator = MemoryEvaluator()
        cases = evaluator.load_extraction_cases()
        assert len(cases) == 20
        assert cases[0].case_id == "ext_001"
        assert len(cases[0].conversation) == 2
        assert len(cases[0].expected_facts) == 3
        assert cases[0].category == "identity"

    def test_all_categories_covered(self):
        """6 种分类均有覆盖。"""
        from tools.eval_memory import MemoryEvaluator
        evaluator = MemoryEvaluator()
        cases = evaluator.load_extraction_cases()
        categories = {c.category for c in cases}
        assert categories == {
            "identity", "preference", "event",
            "opinion", "relationship", "fact",
        }

    def test_case_structure_valid(self):
        """每个用例结构完整。"""
        from tools.eval_memory import MemoryEvaluator
        evaluator = MemoryEvaluator()
        cases = evaluator.load_extraction_cases()
        for case in cases:
            assert case.case_id.startswith("ext_")
            assert len(case.conversation) >= 2
            assert all("role" in t and "content" in t for t in case.conversation)
            assert len(case.expected_facts) >= 1
            assert case.category


class TestLoadRetrievalCases:
    """检索用例加载测试。"""

    def test_load_from_file(self):
        """从 JSON 文件加载检索用例。"""
        from tools.eval_memory import MemoryEvaluator
        evaluator = MemoryEvaluator()
        cases = evaluator.load_retrieval_cases()
        assert len(cases) == 20
        assert cases[0].case_id == "ret_001"
        assert cases[0].query
        assert len(cases[0].expected_memory_ids) >= 1

    def test_retrieval_categories_match(self):
        """检索用例分类与提取用例对应。"""
        from tools.eval_memory import MemoryEvaluator
        evaluator = MemoryEvaluator()
        ext_cases = evaluator.load_extraction_cases()
        ret_cases = evaluator.load_retrieval_cases()
        ext_ids = {c.case_id for c in ext_cases}
        ret_expected = set()
        for rc in ret_cases:
            ret_expected.update(rc.expected_memory_ids)
        # 检索用例引用的 ID 都应在提取用例中
        assert ret_expected.issubset(ext_ids)


class TestCompareSets:
    """集合比较指标计算测试。"""

    def test_perfect_match(self):
        """完全匹配。"""
        from tools.eval_memory import MemoryEvaluator
        extracted = ["用户叫林小北", "用户25岁"]
        expected = ["用户叫林小北", "用户25岁", "用户是软件工程师"]
        tp, fp, fn = MemoryEvaluator._compare_sets(extracted, expected)
        assert tp == 2
        assert fn == 1

    def test_no_match(self):
        """完全不匹配。"""
        from tools.eval_memory import MemoryEvaluator
        extracted = ["天气很好", "今天去公园"]
        expected = ["用户叫林小北"]
        tp, fp, fn = MemoryEvaluator._compare_sets(extracted, expected)
        assert tp == 0
        assert fp == 2
        assert fn == 1

    def test_empty_extracted(self):
        """无提取结果。"""
        from tools.eval_memory import MemoryEvaluator
        tp, fp, fn = MemoryEvaluator._compare_sets([], ["用户叫林小北"])
        assert tp == 0
        assert fp == 0
        assert fn == 1


class TestEvalExtractionWithLLM:
    """使用 mock LLM 的提取评估测试。"""

    def test_extraction_with_mock_llm(self):
        """Mock LLM 返回已知结果，验证指标计算。"""
        from tools.eval_memory import MemoryEvaluator, ExtractionCase

        mock_llm = MagicMock()
        mock_llm.generate.return_value = "用户叫林小北\n用户25岁\n用户是软件工程师"

        evaluator = MemoryEvaluator(llm_client=mock_llm)
        cases = [
            ExtractionCase(
                case_id="test_001",
                conversation=[
                    {"role": "user", "content": "我叫林小北，25岁，软件工程师"},
                    {"role": "assistant", "content": "你好！"},
                ],
                expected_facts=["用户叫林小北", "用户25岁", "用户是软件工程师"],
                category="identity",
            )
        ]
        results = evaluator.eval_extraction(cases)
        assert len(results) == 1
        assert results[0].f1 > 0.5  # 应该有较高 F1

    def test_extraction_no_llm_skipped(self):
        """无 LLM 时跳过评估。"""
        from tools.eval_memory import MemoryEvaluator, ExtractionCase

        evaluator = MemoryEvaluator()
        cases = [
            ExtractionCase(
                case_id="test_002",
                conversation=[],
                expected_facts=["test"],
                category="fact",
            )
        ]
        results = evaluator.eval_extraction(cases)
        assert results[0].precision == -1
        assert "SKIPPED" in results[0].details


class TestEvalRetrievalWithMock:
    """使用 mock 检索的检索评估测试。"""

    def test_retrieval_perfect(self):
        """完美检索（所有预期都在 top-1）。"""
        from tools.eval_memory import MemoryEvaluator, RetrievalCase

        mock_ltm = MagicMock()
        mock_ltm.retrieve.return_value = [
            {"id": "ext_001", "content": "用户叫林小北", "score": 0.9},
            {"id": "ext_002", "content": "用户住在北京", "score": 0.7},
        ]

        evaluator = MemoryEvaluator(long_term=mock_ltm)
        cases = [
            RetrievalCase(
                case_id="test_ret_001",
                query="我叫什么",
                expected_memory_ids=["ext_001"],
                category="identity",
            )
        ]
        results = evaluator.eval_retrieval(cases)
        assert len(results) == 1
        assert results[0].recall_at_k[1] == 1.0
        assert results[0].recall_at_k[3] == 1.0
        assert results[0].mrr == 1.0

    def test_retrieval_miss(self):
        """完全未命中。"""
        from tools.eval_memory import MemoryEvaluator, RetrievalCase

        mock_ltm = MagicMock()
        mock_ltm.retrieve.return_value = [
            {"id": "ext_099", "content": "无关记忆", "score": 0.5},
        ]

        evaluator = MemoryEvaluator(long_term=mock_ltm)
        cases = [
            RetrievalCase(
                case_id="test_ret_002",
                query="不相关的查询",
                expected_memory_ids=["ext_001"],
                category="fact",
            )
        ]
        results = evaluator.eval_retrieval(cases)
        assert results[0].recall_at_k[5] == 0.0
        assert results[0].mrr == 0.0

    def test_retrieval_no_ltm_skipped(self):
        """无长期记忆时跳过。"""
        from tools.eval_memory import MemoryEvaluator, RetrievalCase

        evaluator = MemoryEvaluator()
        cases = [
            RetrievalCase(
                case_id="test_ret_003",
                query="test",
                expected_memory_ids=["ext_001"],
                category="fact",
            )
        ]
        results = evaluator.eval_retrieval(cases)
        assert results[0].mrr == -1
        assert "SKIPPED" in results[0].details


class TestReportGeneration:
    """报告生成测试。"""

    def test_full_report_structure(self):
        """完整报告包含必要章节。"""
        from tools.eval_memory import MemoryEvaluator, EvalResult

        evaluator = MemoryEvaluator()
        ext_results = [
            EvalResult(case_id="e1", precision=0.8, recall=0.7, f1=0.74, details="ok"),
        ]
        ret_results = [
            EvalResult(
                case_id="r1",
                recall_at_k={1: 1.0, 3: 1.0, 5: 1.0},
                mrr=1.0,
                details="ok",
            ),
        ]
        report = evaluator._generate_report(ext_results, ret_results)

        assert "# 知屿记忆质量评估报告" in report
        assert "## 记忆提取评估" in report
        assert "## 记忆检索评估" in report
        assert "## 最差案例" in report

    def test_report_output_to_file(self):
        """报告写入文件。"""
        from tools.eval_memory import MemoryEvaluator

        evaluator = MemoryEvaluator()
        with tempfile.NamedTemporaryFile(
            suffix=".md", delete=False, mode="w", encoding="utf-8"
        ) as f:
            tmp_path = f.name

        try:
            report = evaluator.run_full_eval(tmp_path)
            content = Path(tmp_path).read_text(encoding="utf-8")
            assert content == report
            assert "知屿" in content
        finally:
            Path(tmp_path).unlink(missing_ok=True)
