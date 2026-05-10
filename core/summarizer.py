"""
知屿 (Zhiyu) 对话摘要模块

当短期记忆即将被新对话挤出 deque 时，用 LLM 将旧对话压缩为摘要，
以 category="summary" 存入长期记忆，防止早期重要信息丢失。
"""

import logging

from core.llm_client import LLMClient
from core.prompts import load_prompt

logger = logging.getLogger(__name__)


class ConversationSummarizer:
    """对话摘要器：将旧对话压缩为摘要并存入长期记忆。

    在短期记忆 deque 满载前触发，对即将被挤出的旧对话进行压缩。

    Args:
        llm_client: LLM 客户端实例。
    """

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client
        self._prompt = load_prompt("summarize_conversation.txt")

    def should_summarize(
        self,
        short_term_turn_count: int,
        short_term_max_rounds: int,
    ) -> bool:
        """判断是否需要执行对话摘要。

        当短期记忆使用量超过容量的 80% 时触发。

        Args:
            short_term_turn_count: 当前短期记忆中的对话轮数。
            short_term_max_rounds: 短期记忆最大容量。

        Returns:
            是否应执行摘要。
        """
        if not self._prompt:
            return False
        threshold = int(short_term_max_rounds * 0.8)
        return short_term_turn_count >= threshold

    def summarize(self, turns: list[dict]) -> str:
        """将对话轮次压缩为摘要文本。

        Args:
            turns: 待压缩的对话列表，每项 {"question": ..., "answer": ...}。

        Returns:
            摘要文本。失败时返回空字符串。
        """
        if not turns or not self._prompt:
            return ""

        # 构建对话文本
        lines = []
        for turn in turns:
            lines.append(f"用户: {turn.get('question', '')}")
            lines.append(f"知屿: {turn.get('answer', '')}")
        conversation = "\n".join(lines)

        try:
            summary = self._llm.generate(
                system_prompt=self._prompt,
                user_prompt=conversation,
                temperature=0.2,  # 极低温度，确保摘要忠实原文
            )
            if summary:
                logger.info("对话摘要完成（%d 轮 → %d 字）", len(turns), len(summary))
            return summary.strip()
        except Exception as e:
            logger.error("对话摘要失败: %s", e)
            return ""
