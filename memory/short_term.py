"""
知屿 (Zhiyu) 短期记忆模块

使用内存 Deque 维持最近 N 轮对话上下文，重启即清空。
一问一答为一轮，每轮存储 {"role": "user"/"assistant", "content": "..."} 对。
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ShortTermMemory:
    """短期记忆：当前会话的最近对话轮次。

    Attributes:
        max_rounds: 最大保留轮数，支持 memory_config 或直接指定。
        _turns: 内部 deque，每个元素是一轮对话（question + answer）。
    """

    max_rounds: int | None = None
    memory_config: Any = None
    _turns: deque = field(init=False)

    def __post_init__(self) -> None:
        """初始化 deque，确保 max_rounds 一致。"""
        if self.max_rounds is None:
            if self.memory_config is not None:
                self.max_rounds = self.memory_config.short_term_max_rounds
            else:
                from config import settings
                self.max_rounds = settings.short_term_max_rounds
        self._turns = deque(maxlen=self.max_rounds)

    @property
    def turn_count(self) -> int:
        """当前存储的对话轮数。"""
        return len(self._turns)

    def add_turn(self, question: str, answer: str) -> None:
        """添加一轮对话（用户提问 + AI 回复）。

        Args:
            question: 用户的输入文本。
            answer: AI 的回复文本。
        """
        self._turns.append({"question": question, "answer": answer})

    def get_recent_turns(self, n: int | None = None) -> list[dict]:
        """获取最近 N 轮对话。

        Args:
            n: 返回的轮数，None 表示全部。

        Returns:
            轮次列表，按时间顺序（旧的在前）。
            每个元素为 {"question": ..., "answer": ...}。
        """
        turns_list = list(self._turns)
        if n is not None:
            turns_list = turns_list[-n:]
        return turns_list

    def format_for_prompt(self) -> str:
        """将短期记忆格式化为 Prompt 文本。

        格式示例:
            用户: 你好
            知屿: 嗨，今天怎么样？
            用户: 挺好的

        Returns:
            格式化后的对话文本，空时返回空字符串。
        """
        if not self._turns:
            return ""

        lines = []
        for turn in self._turns:
            lines.append(f"用户: {turn['question']}")
            lines.append(f"知屿: {turn['answer']}")
        return "\n".join(lines)

    def clear(self) -> None:
        """清空短期记忆。通常在会话结束或重启时调用。"""
        self._turns.clear()
