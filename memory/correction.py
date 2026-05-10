"""
知屿 (Zhiyu) 记忆纠错模块

检测用户在对话中的纠正意图，提取需要修改的记忆，
并执行纠错操作（更新或删除）。

流程：关键词匹配 → LLM 二次确认 → 提取纠正信息 → 双写更新
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# 纠错意图关键词（中文）
_CORRECTION_KEYWORDS = [
    "你记错了", "你记错啦", "不是这样的", "不对", "搞错了", "你搞混了",
    "我没说过", "我从来没说", "实际上", "其实是", "其实是这样的",
    "纠正一下", "纠正你", "改一下", "我之前说的是", "你说的不对",
    "记反了", "记混了", "说反了", "你说错了",
]


@dataclass
class CorrectionResult:
    """纠错提取结果。"""

    memory_id: str
    old_content: str
    new_content: str
    action: str  # "update" | "delete" | "uncertain"


class MemoryCorrector:
    """记忆纠错器。

    检测用户对话中的纠正意图，提取需要修改的记忆信息，
    并执行纠错操作。

    Args:
        llm_client: LLM 客户端实例。
        long_term: 长期记忆实例。
    """

    def __init__(self, llm_client: Any, long_term: Any) -> None:
        self._llm = llm_client
        self._long_term = long_term

    def detect_correction_intent(self, user_message: str) -> bool:
        """检测用户是否在纠正 AI 的记忆。

        先用关键词匹配做快速过滤，命中后用 LLM 二次确认。

        Args:
            user_message: 用户消息。

        Returns:
            是否为纠正意图。
        """
        # 第一关：关键词快速匹配
        msg_lower = user_message.lower()
        keyword_hit = any(kw in msg_lower for kw in _CORRECTION_KEYWORDS)
        if not keyword_hit:
            return False

        # 第二关：LLM 二次确认（极简 prompt，< 100 token）
        try:
            from core.prompts import load_prompt
            prompt = load_prompt("detect_correction.txt")
            result = self._llm.generate(prompt, user_message, temperature=0.0)
            return result.strip().lower().startswith("yes")
        except Exception as e:
            logger.debug("纠错意图 LLM 确认失败: %s", e)
            # 降级：关键词命中就认为有纠正意图
            return True

    def extract_correction(
        self,
        user_message: str,
        recalled_memories: list[RecalledMemory],
    ) -> CorrectionResult:
        """从用户消息中提取纠正意图。

        使用 LLM 分析用户消息和最近召回的记忆，
        确定需要修改的记忆 ID 及新内容。

        Args:
            user_message: 用户消息。
            recalled_memories: 本轮召回的记忆列表。

        Returns:
            纠错结果。
        """
        if not recalled_memories:
            return CorrectionResult(
                memory_id="",
                old_content="",
                new_content="",
                action="uncertain",
            )

        try:
            from core.prompts import load_prompt
            prompt = load_prompt("extract_correction.txt")

            # 构造记忆列表文本
            memories_text = "\n".join(
                f"ID: {rm.memory_id}\n内容: {rm.content_preview}"
                for rm in recalled_memories
            )

            user_prompt = (
                f"用户消息: {user_message}\n\n"
                f"本轮召回的记忆:\n{memories_text}\n\n"
                f"请提取纠正信息。"
            )

            result = self._llm.generate(prompt, user_prompt, temperature=0.0)
            return self._parse_correction_result(result, recalled_memories)

        except Exception as e:
            logger.error("纠错提取失败: %s", e)
            return CorrectionResult(
                memory_id="",
                old_content="",
                new_content="",
                action="uncertain",
            )

    def apply_correction(self, correction: CorrectionResult) -> bool:
        """执行纠错操作。

        同时更新 ChromaDB 和 SQLite，并记录纠错日志。

        Args:
            correction: 纠错结果。

        Returns:
            是否成功执行。
        """
        if correction.action == "uncertain" or not correction.memory_id:
            logger.info("纠错意图不明确，跳过执行")
            return False

        try:
            if correction.action == "update":
                # 使用已有的 update_content 方法
                self._long_term.update_content(
                    correction.memory_id,
                    correction.new_content,
                )
                # 记录纠错日志
                self._long_term.add_correction_log(
                    memory_id=correction.memory_id,
                    old_content=correction.old_content,
                    new_content=correction.new_content,
                    source="conversation",
                )
                logger.info(
                    "记忆已纠正: %s → %s",
                    correction.memory_id[:8],
                    correction.new_content[:30],
                )
                return True

            elif correction.action == "delete":
                old_content = correction.old_content
                self._long_term.delete_by_id(correction.memory_id)
                self._long_term.add_correction_log(
                    memory_id=correction.memory_id,
                    old_content=old_content,
                    new_content="[已删除]",
                    source="conversation",
                )
                logger.info("记忆已删除（纠错）: %s", correction.memory_id[:8])
                return True

        except Exception as e:
            logger.error("纠错执行失败: %s", e)
            return False

        return False

    @staticmethod
    def _parse_correction_result(
        llm_output: str,
        recalled_memories: list[RecalledMemory],
    ) -> CorrectionResult:
        """解析 LLM 输出的纠错结果。

        Args:
            llm_output: LLM 原始输出。
            recalled_memories: 召回的记忆列表。

        Returns:
            纠错结果。
        """
        try:
            # 尝试 JSON 解析
            # LLM 可能返回 ```json ... ``` 包裹
            text = llm_output.strip()
            if text.startswith("```"):
                lines = text.split("\n")
                text = "\n".join(lines[1:-1]) if len(lines) > 2 else text

            data = json.loads(text)
            memory_id = data.get("memory_id", "")
            action = data.get("action", "uncertain")
            new_content = data.get("new_content", "")
            old_content = data.get("old_content", "")

            # 验证 memory_id 是否在召回列表中
            valid_ids = {rm.memory_id for rm in recalled_memories}
            if not memory_id or memory_id not in valid_ids:
                # 尝试前缀匹配
                for rm in recalled_memories:
                    if rm.memory_id.startswith(memory_id):
                        memory_id = rm.memory_id
                        break
                else:
                    action = "uncertain"

            if action not in ("update", "delete"):
                action = "uncertain"

            return CorrectionResult(
                memory_id=memory_id,
                old_content=old_content,
                new_content=new_content,
                action=action,
            )

        except (json.JSONDecodeError, TypeError, KeyError):
            logger.debug("纠错结果解析失败，原始输出: %s", llm_output[:100])
            return CorrectionResult(
                memory_id="",
                old_content="",
                new_content="",
                action="uncertain",
            )
