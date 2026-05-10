"""
知屿 (Zhiyu) 上下文构建器模块

按硬性顺序组装 Prompt：
1. System Prompt（人格设定 + 长期记忆）
2. 短期记忆展开为 user/assistant messages
3. 当前用户输入

各部分有 Token 预算约束，超出时按重要性截断。
最终输出为 messages 数组，供 LLMClient.generate_messages() 使用。
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime

from config import settings
from core.prompts import CHARS_PER_TOKEN, estimate_tokens, load_prompt
from memory.short_term import ShortTermMemory

logger = logging.getLogger(__name__)


class BuiltContext:
    """构建完成的上下文。

    Attributes:
        messages: OpenAI 格式的消息数组，
            [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}, ...]
        retrieved_memory_ids: 本次检索命中的记忆 ID 列表（供后续强化用）。
        memory_section: 记忆片段文本（供调试/日志）。
    """

    def __init__(
        self,
        messages: list[dict[str, str]] | None = None,
        retrieved_memory_ids: list[str] | None = None,
        memory_section: str | None = None,
    ) -> None:
        self.messages = messages or []
        self.retrieved_memory_ids = retrieved_memory_ids or []
        self.memory_section = memory_section


class ContextBuilder:
    """上下文构建器。

    Token 预算从 memory_config 或 settings 读取。
    支持注入情感指导，动态调整回复语气。

    Args:
        short_term: 短期记忆实例。
        memory_config: 可选的内存配置（新路径）。
    """

    def __init__(self, short_term: ShortTermMemory, memory_config=None) -> None:
        self._short_term = short_term
        self._memory_config = memory_config
        self._persona = load_prompt("persona.txt")

    def _cfg(self, attr: str, default: int) -> int:
        """获取配置值，优先使用注入的 memory_config，fallback 到全局 settings。"""
        if self._memory_config is not None:
            return getattr(self._memory_config, attr, default)
        from config import settings
        return getattr(settings, attr, default)

    def build(
        self,
        user_input: str,
        retrieved_memories: list[dict] | None = None,
        emotion_guidance: str = "",
        round_count: int = 0,
        personality_additions: str = "",
        file_contents: list[dict] | None = None,
    ) -> BuiltContext:
        """组装完整的 messages 数组上下文。

        消息结构：
        1. {"role": "system", "content": 人格设定 + 情感指导 + 长期记忆 + 性格参数}
        2. {"role": "user/assistant", ...} × N （短期对话历史）
        3. {"role": "user", "content": 用户当前输入}

        Args:
            user_input: 用户当前输入。
            retrieved_memories: 从长期记忆检索到的记忆列表。
            emotion_guidance: 情感指导文本。
            round_count: 当前对话轮次。
            personality_additions: 性格演化追加指令。
            file_contents: 文件内容列表，每项包含 filename 和 content。

        Returns:
            BuiltContext 包含 messages 数组和被命中的记忆 ID 列表。
        """
        retrieved_memories = retrieved_memories or []
        file_contents = file_contents or []
        memory_ids = [m.get("id", "") for m in retrieved_memories if m.get("id")]

        # ── 1. System Prompt（人格设定 + 情感指导 + 长期记忆）──
        system_parts: list[str] = []

        persona = self._truncate_by_tokens(
            self._persona,
            self._cfg("system_prompt_token_budget", 500),
        )
        system_parts.append(persona)

        # 注入情感语气指导（如果有）
        if emotion_guidance:
            system_parts.append(f"\n## 当前对方的情绪\n{emotion_guidance}")

        # 注入性格演化参数（如果有）
        if personality_additions:
            system_parts.append(f"\n## 性格与风格\n{personality_additions}")

        # 注入会话元信息（第几轮对话、时间等）
        if round_count > 0:
            now_str = datetime.now().strftime("%Y年%m月%d日 %H:%M")
            meta_info = (
                f"\n## 会话信息\n"
                f"当前是本次对话的第 {round_count} 轮，时间: {now_str}。"
                f"如果合适的话，可以基于对话的进展自然地调整话题深度和节奏。"
            )
            system_parts.append(meta_info)

        memory_section = None
        if retrieved_memories:
            memory_section = self._build_memory_section(retrieved_memories)
            memory_section = self._truncate_by_tokens(
                memory_section,
                self._cfg("long_term_token_budget", 2000),
            )
            system_parts.append(memory_section)

        system_content = "\n\n".join(system_parts)

        # ── 2. 短期记忆展开为 messages（user/assistant 交替）──
        messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]

        turns = self._short_term.get_recent_turns()
        if turns:
            short_term_tokens = 0
            short_term_budget = self._cfg("short_term_token_budget", 4000)

            # 从最新轮开始倒序添加，确保最近的对话优先保留
            budgeted_turns: list[dict] = []
            for turn in reversed(turns):
                q_tokens = estimate_tokens(turn["question"])
                a_tokens = estimate_tokens(turn["answer"])
                turn_tokens = q_tokens + a_tokens

                if short_term_tokens + turn_tokens > short_term_budget:
                    break

                budgeted_turns.append(turn)
                short_term_tokens += turn_tokens

            # 恢复正序（旧的在前）
            for turn in reversed(budgeted_turns):
                messages.append({"role": "user", "content": turn["question"]})
                messages.append({"role": "assistant", "content": turn["answer"]})

        # ── 3. 用户当前输入（截断保险）──
        user_message = self._truncate_by_tokens(
            user_input,
            self._cfg("user_input_token_budget", 1000),
        )

        # 注入文件内容（作为独立消息对，而非拼接在一条消息里）
        # 这种结构让 LLM 更容易区分"文件内容"和"用户问题"
        if file_contents:
            file_protocol = self._build_file_grounding_protocol(file_contents)
            # 文件证据协议拼到 system，优先级高于 user 指令
            messages[0]["content"] = messages[0]["content"] + "\n\n" + file_protocol

            file_section = self._build_file_section(file_contents)
            file_section = self._truncate_by_tokens(
                file_section,
                self._cfg("file_content_token_budget", 6000),
            )
            # 先发文件内容
            messages.append({"role": "user", "content": file_section})
            # AI 确认收到，确保 LLM 先"阅读"文件
            messages.append({"role": "assistant", "content": "好的，我看完了。"})

        # 再发实际用户问题
        messages.append({"role": "user", "content": user_message})

        return BuiltContext(
            messages=messages,
            retrieved_memory_ids=memory_ids,
            memory_section=memory_section,
        )

    def _build_memory_section(self, memories: list[dict]) -> str:
        """将检索到的记忆格式化为 Prompt 片段。

        带有明确的自然使用指令，禁止暴露"记忆"相关术语。

        Args:
            memories: 记忆列表，每项包含 content 和 score。

        Returns:
            格式化的记忆片段。
        """
        if not memories:
            return ""

        lines = [
            "## 你脑海中关于对方的印象",
            "以下是你在之前的相处中自然记住的事情。请自然地在对话中使用这些信息，就像你本来就知道一样。",
            "绝对不要说「根据记录」「我查了一下」「你之前说过」这类话。",
            "",
        ]

        for i, mem in enumerate(memories, 1):
            cat = mem.get("category", "")
            # 使用中文标签避免暴露内部分类术语
            _cat_labels = {
                "identity": "身份", "preference": "偏好", "event": "经历",
                "opinion": "观点", "relationship": "关系", "fact": "事实",
                "summary": "摘要",
            }
            cat_label = _cat_labels.get(cat, cat)
            cat_tag = f"[{cat_label}] " if cat_label else ""
            linked_id = mem.get("graph_linked", "")
            importance = mem.get("importance", 0.5)

            # 重要性标签
            if importance >= 0.8:
                imp_tag = " ★"
            elif importance >= 0.6:
                imp_tag = " ☆"
            else:
                imp_tag = ""

            line = f"{i}. {cat_tag}{mem['content']}{imp_tag}"
            if linked_id:
                line += " [关联补充]"
            lines.append(line)

        return "\n".join(lines)

    def _build_file_section(self, files: list[dict]) -> str:
        """将文件内容格式化为 Prompt 片段。

        Args:
            files: 文件列表，每项包含 filename 和 content。

        Returns:
            格式化的文件片段。
        """
        if not files:
            return ""

        lines = [
            "以下是我分享给你的文件原文内容，请仔细阅读后根据内容回答我的问题：",
            "",
        ]

        for f in files:
            filename = f.get("filename", "未知文件")
            content = f.get("content", "")
            truncated = f.get("truncated", False)
            content_with_lines = self._with_line_numbers(content)

            lines.append(f"--- {filename} ---")
            lines.append(content_with_lines)
            if truncated:
                lines.append("（文件内容过长，已截断）")
            lines.append("---")
            lines.append("")

        lines.append("请严格基于上面的文件内容进行回复，不要编造文件中没有的信息。")

        return "\n".join(lines)

    @staticmethod
    def _with_line_numbers(content: str, max_lines: int = 220) -> str:
        """为文件内容增加行号，便于回答时做证据定位。"""
        if not content:
            return ""

        rows = content.splitlines()
        truncated = len(rows) > max_lines
        rows = rows[:max_lines]
        numbered = [f"{idx + 1:04d}: {line}" for idx, line in enumerate(rows)]
        if truncated:
            numbered.append("...（后续行已省略）")
        return "\n".join(numbered)

    @staticmethod
    def _build_file_grounding_protocol(files: list[dict]) -> str:
        """构建文件问答的硬约束协议，降低幻觉。"""
        file_names = [f.get("filename", "未知文件") for f in files]
        joined_names = "、".join(file_names)

        return (
            "## 文件证据回答协议\n"
            f"当前轮次你必须仅依据这些文件作答：{joined_names}。\n"
            "规则：\n"
            "1) 只允许使用文件里明确出现的信息，禁止补写、脑补、猜测剧情。\n"
            "2) 如果问题在文件中找不到依据，直接回答“文件中未提及该信息”。\n"
            "3) 回答后给出“证据”行，格式为：证据: [文件名:L起始行-L结束行]。\n"
            "4) 若文件内容被截断，且问题可能落在截断范围，必须明确说明“当前文件被截断，结论可能不完整”。"
        )

    @staticmethod
    def _truncate_by_tokens(text: str, max_tokens: int) -> str:
        """按 Token 估算截断文本。

        从末尾向前截断到最近的换行符或句号，保持语义完整。

        Args:
            text: 原始文本。
            max_tokens: 最大 Token 数。

        Returns:
            截断后的文本。
        """
        if estimate_tokens(text) <= max_tokens:
            return text

        # 反推大致的字符上限
        max_chars = int(max_tokens / CHARS_PER_TOKEN)

        truncated = text[:max_chars]

        # 尝试在最近的换行符或句号处截断
        for sep in ["\n", "。", ".", "！", "!", "？", "?", "；", ";"]:
            last_sep = truncated.rfind(sep)
            if last_sep > max_chars * 0.5:  # 不要截太多
                truncated = truncated[: last_sep + 1]
                break

        return truncated
