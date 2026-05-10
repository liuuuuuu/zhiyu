"""
知屿 (Zhiyu) 记忆质量评估工具

离线可运行的 eval 流水线，覆盖：
- 提取精确率/召回率/F1
- 检索 Recall@3/5/MRR
- 全量评估输出 Markdown 报告

用法:
    python tools/eval_memory.py --mode extraction --output report.md
    python tools/eval_memory.py --mode retrieval --output report.md
    python tools/eval_memory.py --mode full --output report.md
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 确保项目根目录在 Python 路径中
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EVAL_DATA_DIR = Path(__file__).parent / "eval_data"


@dataclass
class ExtractionCase:
    """提取评估用例。"""
    case_id: str
    conversation: list[dict[str, str]]  # [{"role": "user"/"assistant", "content": "..."}]
    expected_facts: list[str]  # 预期应该提取出的记忆条目
    category: str  # 预期分类


@dataclass
class RetrievalCase:
    """检索评估用例。"""
    case_id: str
    query: str
    expected_memory_ids: list[str]  # 预期应该被检索到的记忆 ID
    category: str


@dataclass
class EvalResult:
    """单项评估结果。"""
    case_id: str
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    recall_at_k: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    details: str = ""


class MemoryEvaluator:
    """记忆系统质量评估器。

    Args:
        llm_client: LLM 客户端（用于模拟提取）。
        long_term: 长期记忆实例（用于模拟检索）。
    """

    def __init__(self, llm_client: Any = None, long_term: Any = None) -> None:
        self._llm = llm_client
        self._long_term = long_term

    def load_extraction_cases(self, path: str | Path | None = None) -> list[ExtractionCase]:
        """加载提取测试用例。"""
        if path is None:
            path = EVAL_DATA_DIR / "extraction_cases.json"
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [
            ExtractionCase(
                case_id=c["case_id"],
                conversation=c["conversation"],
                expected_facts=c["expected_facts"],
                category=c["category"],
            )
            for c in data
        ]

    def load_retrieval_cases(self, path: str | Path | None = None) -> list[RetrievalCase]:
        """加载检索测试用例。"""
        if path is None:
            path = EVAL_DATA_DIR / "retrieval_cases.json"
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [
            RetrievalCase(
                case_id=c["case_id"],
                query=c["query"],
                expected_memory_ids=c["expected_memory_ids"],
                category=c["category"],
            )
            for c in data
        ]

    def eval_extraction(
        self,
        cases: list[ExtractionCase] | None = None,
    ) -> list[EvalResult]:
        """评估记忆提取质量。

        对每个用例，将对话输入 LLM 提取记忆，与标准答案对比。
        需要实际 LLM 调用；测试中可传入 mock 结果。

        Args:
            cases: 测试用例列表。None 则从文件加载。

        Returns:
            评估结果列表。
        """
        if cases is None:
            cases = self.load_extraction_cases()
        if not cases:
            return []

        results: list[EvalResult] = []
        for case in cases:
            result = EvalResult(case_id=case.case_id)

            if self._llm is not None:
                # 实际 LLM 提取
                try:
                    extracted = self._simulate_extraction(case.conversation)
                    tp, fp, fn = self._compare_sets(
                        extracted, case.expected_facts
                    )
                    result.precision = tp / max(tp + fp, 1)
                    result.recall = tp / max(tp + fn, 1)
                    result.f1 = (
                        2 * result.precision * result.recall
                        / max(result.precision + result.recall, 1e-9)
                    )
                    result.details = (
                        f"TP={tp}, FP={fp}, FN={fn}, "
                        f"extracted={len(extracted)}, expected={len(case.expected_facts)}"
                    )
                except Exception as e:
                    result.details = f"ERROR: {e}"
            else:
                # 无 LLM 时仅解析用例结构
                result.details = "SKIPPED (no LLM client)"
                result.precision = -1
                result.recall = -1
                result.f1 = -1

            results.append(result)
        return results

    def eval_retrieval(
        self,
        cases: list[RetrievalCase] | None = None,
    ) -> list[EvalResult]:
        """评估记忆检索质量。

        对每个用例，执行检索并检查相关记忆是否在 top-K 中。

        Args:
            cases: 测试用例列表。None 则从文件加载。

        Returns:
            评估结果列表。
        """
        if cases is None:
            cases = self.load_retrieval_cases()
        if not cases:
            return []

        results: list[EvalResult] = []
        for case in cases:
            result = EvalResult(case_id=case.case_id)

            if self._long_term is not None:
                try:
                    retrieved = self._long_term.retrieve(case.query, limit=10)
                    retrieved_ids = [r.get("id", "") for r in retrieved]
                    expected = set(case.expected_memory_ids)

                    for k in (1, 3, 5):
                        hits = sum(
                            1 for rid in retrieved_ids[:k]
                            if rid in expected or any(
                                rid.startswith(eid) for eid in expected
                            )
                        )
                        result.recall_at_k[k] = hits / max(len(expected), 1)

                    # MRR (Mean Reciprocal Rank)
                    mrr = 0.0
                    for rank, rid in enumerate(retrieved_ids, 1):
                        if any(
                            rid in expected or rid.startswith(eid)
                            for eid in expected
                        ):
                            mrr = 1.0 / rank
                            break
                    result.mrr = mrr

                    result.details = (
                        f"R@1={result.recall_at_k.get(1, 0):.2f}, "
                        f"R@3={result.recall_at_k.get(3, 0):.2f}, "
                        f"R@5={result.recall_at_k.get(5, 0):.2f}, "
                        f"MRR={mrr:.3f}, "
                        f"expected={len(expected)}, "
                        f"retrieved={len(retrieved_ids)}"
                    )
                except Exception as e:
                    result.details = f"ERROR: {e}"
            else:
                result.details = "SKIPPED (no long_term memory)"
                result.mrr = -1

            results.append(result)
        return results

    def run_full_eval(self, output_path: str | Path | None = None) -> str:
        """运行完整评估，输出 Markdown 报告。

        Args:
            output_path: 报告输出路径。None 则打印到 stdout。

        Returns:
            Markdown 格式的报告文本。
        """
        ext_cases = self.load_extraction_cases()
        ret_cases = self.load_retrieval_cases()

        ext_results = self.eval_extraction(ext_cases)
        ret_results = self.eval_retrieval(ret_cases)

        report = self._generate_report(ext_results, ret_results)

        if output_path:
            Path(output_path).write_text(report, encoding="utf-8")
        return report

    def _simulate_extraction(
        self, conversation: list[dict[str, str]]
    ) -> list[str]:
        """模拟 LLM 提取记忆。

        将对话文本发送给 LLM，提取关键事实。

        Args:
            conversation: 对话列表。

        Returns:
            提取的记忆条目列表。
        """
        if self._llm is None:
            return []

        # 构造提取 prompt
        conv_text = "\n".join(
            f"{t['role']}: {t['content']}" for t in conversation
        )
        prompt = (
            "从以下对话中提取应该记住的关键信息，每行一条，使用第三人称：\n"
            f"{conv_text}\n"
            "请输出提取的信息，每行一条："
        )

        result = self._llm.generate(prompt)
        if not result:
            return []

        return [line.strip() for line in result.strip().split("\n") if line.strip()]

    @staticmethod
    def _compare_sets(extracted: list[str], expected: list[str]) -> tuple[int, int, int]:
        """简单集合比较（基于子串重合度）。

        对中文使用滑动窗口 n-gram，对英文使用单词级匹配。

        Args:
            extracted: LLM 提取的记忆条目。
            expected: 标准答案。

        Returns:
            (TP, FP, FN) 元组。
        """
        def _get_ngrams(text: str, n: int = 2) -> set[str]:
            """提取文本的 n-gram 集合。"""
            return {text[i:i + n] for i in range(len(text) - n + 1)} if len(text) >= n else {text}

        def _extract_keywords(text: str) -> set[str]:
            """提取关键词（中英文混合处理）。"""
            keywords = set()
            # 提取中文 bigram
            for char in text:
                if '\u4e00' <= char <= '\u9fff':
                    keywords.update(_get_ngrams(text, 2))
                    break
            # 提取英文单词
            import re
            english_words = re.findall(r'[a-zA-Z0-9]+', text)
            keywords.update(w.lower() for w in english_words if len(w) >= 2)
            # 提取数字
            numbers = re.findall(r'\d+', text)
            keywords.update(numbers)
            return keywords

        # 为每个预期事实建立关键词集合
        expected_sets = [_extract_keywords(fact) for fact in expected]

        tp = 0
        matched_expected = set()

        for ext in extracted:
            ext_kw = _extract_keywords(ext)
            # 检查是否与某个未匹配的预期事实有足够的重合
            best_overlap = 0
            best_idx = -1
            for i, exp_kw in enumerate(expected_sets):
                if i in matched_expected:
                    continue
                overlap = len(ext_kw & exp_kw)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_idx = i
            # 至少有 2 个关键词重合才认为匹配
            if best_overlap >= 2:
                tp += 1
                matched_expected.add(best_idx)

        fp = max(len(extracted) - tp, 0)
        fn = len(expected) - len(matched_expected)
        return tp, fp, fn

    @staticmethod
    def _generate_report(
        ext_results: list[EvalResult],
        ret_results: list[EvalResult],
    ) -> str:
        """生成 Markdown 评估报告。"""
        lines = [
            "# 知屿记忆质量评估报告",
            f"\n**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
        ]

        # ── 提取评估 ──
        lines.append("## 记忆提取评估\n")
        valid_ext = [r for r in ext_results if r.precision >= 0]
        if valid_ext:
            avg_p = sum(r.precision for r in valid_ext) / len(valid_ext)
            avg_r = sum(r.recall for r in valid_ext) / len(valid_ext)
            avg_f1 = sum(r.f1 for r in valid_ext) / len(valid_ext)
            lines.append(f"| 指标 | 值 |")
            lines.append(f"|------|----|")
            lines.append(f"| 平均精确率 | {avg_p:.2%} |")
            lines.append(f"| 平均召回率 | {avg_r:.2%} |")
            lines.append(f"| 平均 F1 | {avg_f1:.2%} |")
            lines.append(f"| 用例数 | {len(valid_ext)} |")
        else:
            lines.append("*无可用结果（未配置 LLM 客户端）*\n")

        lines.append("\n### 分项详情\n")
        lines.append("| 用例ID | P | R | F1 | 详情 |")
        lines.append("|--------|---|---|----|------|")
        for r in ext_results:
            if r.precision >= 0:
                lines.append(
                    f"| {r.case_id} | {r.precision:.2%} | {r.recall:.2%} "
                    f"| {r.f1:.2%} | {r.details} |"
                )
            else:
                lines.append(f"| {r.case_id} | — | — | — | {r.details} |")

        # ── 检索评估 ──
        lines.append("\n## 记忆检索评估\n")
        valid_ret = [r for r in ret_results if r.mrr >= 0]
        if valid_ret:
            avg_r3 = sum(r.recall_at_k.get(3, 0) for r in valid_ret) / len(valid_ret)
            avg_r5 = sum(r.recall_at_k.get(5, 0) for r in valid_ret) / len(valid_ret)
            avg_mrr = sum(r.mrr for r in valid_ret) / len(valid_ret)
            lines.append(f"| 指标 | 值 |")
            lines.append(f"|------|----|")
            lines.append(f"| Recall@3 | {avg_r3:.2%} |")
            lines.append(f"| Recall@5 | {avg_r5:.2%} |")
            lines.append(f"| MRR | {avg_mrr:.3f} |")
            lines.append(f"| 用例数 | {len(valid_ret)} |")
        else:
            lines.append("*无可用结果（未配置长期记忆实例）*\n")

        lines.append("\n### 分项详情\n")
        lines.append("| 用例ID | R@3 | R@5 | MRR | 详情 |")
        lines.append("|--------|-----|-----|------|------|")
        for r in ret_results:
            if r.mrr >= 0:
                lines.append(
                    f"| {r.case_id} | {r.recall_at_k.get(3, 0):.2%} "
                    f"| {r.recall_at_k.get(5, 0):.2%} "
                    f"| {r.mrr:.3f} | {r.details} |"
                )
            else:
                lines.append(f"| {r.case_id} | — | — | — | {r.details} |")

        # ── 最差案例 ──
        lines.append("\n## 最差案例 Top 5\n")
        worst = sorted(ext_results, key=lambda r: r.f1)[:5]
        for i, r in enumerate(worst, 1):
            lines.append(f"{i}. **{r.case_id}** — F1={r.f1:.2%}, {r.details}")

        lines.append("")
        return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="知屿记忆质量评估")
    parser.add_argument(
        "--mode", choices=["extraction", "retrieval", "full"],
        default="full",
        help="评估模式",
    )
    parser.add_argument(
        "--output", "-o", default=None,
        help="报告输出路径（默认打印到 stdout）",
    )
    args = parser.parse_args()

    evaluator = MemoryEvaluator()

    if args.mode == "extraction":
        cases = evaluator.load_extraction_cases()
        results = evaluator.eval_extraction(cases)
        for r in results:
            print(f"[{r.case_id}] P={r.precision:.2%} R={r.recall:.2%} F1={r.f1:.2%} | {r.details}")
    elif args.mode == "retrieval":
        cases = evaluator.load_retrieval_cases()
        results = evaluator.eval_retrieval(cases)
        for r in results:
            print(f"[{r.case_id}] R@3={r.recall_at_k.get(3, 0):.2%} R@5={r.recall_at_k.get(5, 0):.2%} MRR={r.mrr:.3f} | {r.details}")
    elif args.mode == "full":
        report = evaluator.run_full_eval(args.output)
        print(report)


if __name__ == "__main__":
    main()
