"""
知屿 (Zhiyu) 记忆裁决器模块

在满足触发条件时，将近期对话发送给 LLM 进行记忆评估：
1. 抽取事实 + 打分
2. 过滤低重要性项
3. ChromaDB 去重（相似度 > 阈值则强化而非新增）
4. 写入长期记忆
"""

import json
import logging
import re
from uuid import uuid4

from config import settings
from core.llm_client import LLMClient
from core.prompts import load_prompt
from memory.long_term import LongTermMemory

logger = logging.getLogger(__name__)


# 情绪/身份关键词快速触发列表（作为 LLM 判断的补充，避免每次都调 API）
_TRIGGER_KEYWORDS = {"我叫", "我今年", "我喜欢", "我讨厌", "我爱", "我恨", "我是", "我住", "我在", "我养了"}


class MemoryJudge:
    """记忆裁决器：评估对话并决定哪些信息值得长期记住。

    Args:
        llm_client: LLM 客户端实例。
        long_term: 长期记忆实例。
        graph: 记忆图谱实例（可选）。
    """

    def __init__(
        self,
        llm_client: LLMClient,
        long_term: LongTermMemory,
        graph: "MemoryGraph | None" = None,
    ) -> None:
        self._llm = llm_client
        self._long_term = long_term
        self._graph = graph
        self._extract_prompt = load_prompt("extract_info.txt")
        self._score_prompt = load_prompt("score_importance.txt")
        self._should_remember_prompt = load_prompt("should_remember.txt")
        self._conflict_prompt = load_prompt("detect_conflict.txt")
        self._link_prompt = load_prompt("discover_links.txt")

    def should_trigger(self, user_input: str, round_count: int) -> bool:
        """判断是否应触发记忆裁决。

        触发条件（满足任一即可）：
        1. 对话轮数 % N == 0（周期性触发）
        2. 用户输入包含身份/情感关键词（快速触发，省一次 API 调用）
        3. LLM 判断对话可能包含值得记住的信息（智能触发）

        Args:
            user_input: 用户当前输入。
            round_count: 当前对话轮数（从 1 开始）。

        Returns:
            是否触发裁决。
        """
        # 轮数触发（周期性）
        if round_count > 0 and round_count % settings.write_every_n_rounds == 0:
            return True

        # 关键词快速触发（高频匹配，无需调 API）
        for keyword in _TRIGGER_KEYWORDS:
            if keyword in user_input:
                return True

        # LLM 智能触发（仅在前两个条件都不满足时调用）
        if self._should_remember_prompt:
            return self._llm_should_remember(user_input)

        return False

    def _llm_should_remember(self, user_input: str) -> bool:
        """用 LLM 判断用户消息是否可能包含值得记住的信息。

        Args:
            user_input: 用户当前输入。

        Returns:
            是否应触发记忆裁决。
        """
        try:
            raw = self._llm.generate(
                system_prompt=self._should_remember_prompt,
                user_prompt=user_input,
                temperature=0.1,  # 极低温度，确保确定性输出
            )
            cleaned = self._clean_json_response(raw)
            data = json.loads(cleaned)
            return bool(data.get("should_remember", False))
        except Exception:
            # LLM 判断失败时不触发（宁可不记也不错误调用）
            return False

    def judge(self, recent_turns: list[dict]) -> None:
        """执行记忆裁决流程（同步）。

        将最近几轮对话发送给 LLM 提取事实，过滤、去重后写入长期记忆。

        Args:
            recent_turns: 最近 N 轮对话，每项 {"question": ..., "answer": ...}。
        """
        if not recent_turns:
            return

        # 构建对话文本
        conversation_text = self._format_conversation(recent_turns)

        # Step 1: 抽取与打分
        facts = self._extract_facts(conversation_text)
        if not facts:
            logger.debug("未提取到任何事实信息")
            return

        logger.info("从对话中提取到 %d 条候选记忆", len(facts))

        # Step 2: 过滤（丢弃 importance < threshold）
        filtered = [f for f in facts if f["importance"] >= settings.importance_threshold]
        if not filtered:
            logger.debug("所有候选记忆重要性低于阈值 %.1f，全部丢弃", settings.importance_threshold)
            return

        logger.info("过滤后剩余 %d 条候选记忆", len(filtered))

        # Step 3: 去重 + Step 4: 写入
        new_facts: list[dict] = []
        for fact in filtered:
            content = fact["content"]
            importance = fact["importance"]

            # 获取 embedding 用于去重检查
            try:
                embedding = self._llm.get_embedding(content)
            except Exception as e:
                logger.error("向量化失败，跳过: %s - %s", content[:30], e)
                continue

            # 去重 + 冲突检查
            existing = self._long_term.check_similarity(content, embedding)
            if existing:
                # 检查是否为冲突记忆（而非简单重复）
                conflict_result = self._detect_conflict(
                    existing["content"], content,
                )
                if conflict_result and conflict_result.get("is_conflicting"):
                    # 冲突记忆：更新旧记忆内容为新版本
                    resolution = conflict_result.get("resolution", content)
                    self._long_term.update_content(existing["id"], resolution)
                    logger.info(
                        "冲突记忆更新（%s）: %s → %s",
                        conflict_result.get("conflict_type", "unknown"),
                        existing["content"][:40],
                        resolution[:40],
                    )
                else:
                    # 简单重复/互补：执行强化
                    logger.info(
                        "记忆重复（相似度 %.2f），执行强化: %s",
                        existing["similarity"],
                        content[:50],
                    )
                    self._long_term.strengthen(existing["id"])
                continue

            # 通过去重，准备写入
            new_facts.append({
                "id": str(uuid4()),
                "content": content,
                "category": fact.get("category", "fact"),
                "importance": importance,
                "keywords": fact.get("keywords", []),
            })

        # 写入长期记忆
        if new_facts:
            self._long_term.write(new_facts)

            # 异步发现记忆关联（Phase 7 图谱）
            if self._graph and self._link_prompt:
                self._long_term.submit_async(
                    self._discover_links, new_facts,
                )

    def judge_async(self, recent_turns: list[dict]) -> None:
        """异步执行记忆裁决（不阻塞主线程）。

        异常不会静默丢弃，会记录到 logger.error。

        Args:
            recent_turns: 最近 N 轮对话。
        """
        if not recent_turns:
            return

        def _safe_judge():
            try:
                self.judge(recent_turns)
            except Exception as e:
                logger.error("异步记忆裁决失败（数据可能丢失）: %s", e, exc_info=True)

        # 通过 long_term 的公共方法提交异步任务，避免直接访问 _executor
        self._long_term.submit_async(_safe_judge)

    def _extract_facts(self, conversation_text: str) -> list[dict]:
        """调用 LLM 从对话中提取事实信息。

        强制输出纯 JSON，自动清理 Markdown 代码块标记。

        Args:
            conversation_text: 格式化的对话文本。

        Returns:
            事实列表，每项包含 content 和 importance。
            解析失败时返回空列表。
        """
        system_prompt = self._extract_prompt
        if self._score_prompt:
            system_prompt += "\n\n" + self._score_prompt

        user_prompt = f"以下是近期对话内容：\n\n{conversation_text}"

        try:
            raw_response = self._llm.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.3,  # 低温度，确保结构化输出
            )
        except Exception as e:
            logger.error("LLM 抽取调用失败: %s", e)
            return []

        # 清理可能存在的 Markdown 代码块标记
        cleaned = self._clean_json_response(raw_response)

        # 解析 JSON
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.error("JSON 解析失败: %s\n原始响应: %s", e, raw_response[:200])
            return []

        facts = data.get("facts", [])
        if not isinstance(facts, list):
            logger.error("facts 字段不是列表: %s", type(facts))
            return []

        # 验证每条 fact 的结构
        valid_facts = []
        for fact in facts:
            if not isinstance(fact, dict):
                continue
            content = fact.get("content", "").strip()
            importance = fact.get("importance", 0.0)
            category = fact.get("category", "fact").strip().lower()
            if not content:
                continue

            # 校验 category 合法性
            valid_categories = {
                "identity", "preference", "event", "opinion", "relationship", "fact",
            }
            if category not in valid_categories:
                category = "fact"

            # 确保重要性在合理范围
            try:
                importance = float(importance)
                importance = max(0.0, min(1.0, importance))
            except (ValueError, TypeError):
                importance = 0.5

            keywords = self._normalize_keywords(fact.get("keywords", []))
            valid_facts.append({
                "content": content,
                "category": category,
                "importance": importance,
                "keywords": keywords,
            })

        return valid_facts

    @staticmethod
    def _normalize_keywords(raw_keywords: object) -> list[str]:
        """将 LLM 产出的关键词字段规范化为字符串列表。"""
        if isinstance(raw_keywords, list):
            normalized = [str(item).strip() for item in raw_keywords if str(item).strip()]
        elif isinstance(raw_keywords, str):
            raw = raw_keywords.strip()
            if not raw:
                return []
            # 兼容逗号分隔字符串
            if "," in raw:
                normalized = [kw.strip() for kw in raw.split(",") if kw.strip()]
            else:
                normalized = [raw]
        else:
            return []

        # 去重并限制上限，防止异常输出污染检索。
        unique: list[str] = []
        seen: set[str] = set()
        for kw in normalized:
            k = kw.lower()
            if k in seen:
                continue
            seen.add(k)
            unique.append(kw)
            if len(unique) >= 8:
                break
        return unique

    def _format_conversation(self, turns: list[dict]) -> str:
        """将轮次列表格式化为对话文本。

        Args:
            turns: 轮次列表，每项 {"question": ..., "answer": ...}。

        Returns:
            格式化的对话字符串。
        """
        lines = []
        for turn in turns:
            lines.append(f"用户: {turn.get('question', '')}")
            lines.append(f"知屿: {turn.get('answer', '')}")
        return "\n".join(lines)

    @staticmethod
    def _clean_json_response(text: str) -> str:
        """清理 LLM 返回的 JSON 文本，移除 Markdown 代码块标记等。

        Args:
            text: LLM 的原始响应文本。

        Returns:
            清理后的纯 JSON 字符串。
        """
        text = text.strip()

        # 移除 ```json ... ``` 和 ``` ... ``` 包裹
        pattern = r"^```(?:json)?\s*\n?(.*?)\n?\s*```$"
        match = re.match(pattern, text, re.DOTALL)
        if match:
            text = match.group(1).strip()

        return text

    def _discover_links(self, new_facts: list[dict]) -> None:
        """为新写入的记忆发现与已有记忆的关联。

        Args:
            new_facts: 新写入的记忆列表（已包含 id）。
        """
        if not self._graph or not self._link_prompt:
            return

        # 获取部分已有记忆作为候选（最多 20 条，按重要性排序）
        existing_memories = self._long_term.list_all()
        if not existing_memories:
            return

        existing_memories.sort(key=lambda m: m["importance"], reverse=True)
        candidates = existing_memories[:20]

        for fact in new_facts:
            fact_id = fact.get("id", "")
            fact_content = fact.get("content", "")
            if not fact_id or not fact_content:
                continue

            # 过滤掉与候选相同 ID 的记忆
            filtered = [m for m in candidates if m["id"] != fact_id]
            if not filtered:
                continue

            # 构建 prompt
            existing_text = "\n".join(
                f"- ID: {m['id']}  内容: {m['content']}"
                for m in filtered[:10]  # 最多 10 条候选
            )

            prompt = self._link_prompt.replace("{new_memory}", fact_content)
            prompt = prompt.replace("{existing_memories}", existing_text)

            try:
                raw = self._llm.generate(
                    system_prompt=prompt,
                    user_prompt="请分析关联。",
                    temperature=0.1,
                )
                cleaned = self._clean_json_response(raw)
                data = json.loads(cleaned)
                links = data.get("links", [])

                if not isinstance(links, list):
                    continue

                for link in links:
                    if not isinstance(link, dict):
                        continue
                    target_id = str(link.get("target_id", ""))
                    relation_type = str(link.get("relation_type", "related_to"))
                    reason = str(link.get("reason", ""))

                    if target_id and target_id != fact_id:
                        self._graph.add_link(
                            source_id=fact_id,
                            target_id=target_id,
                            relation_type=relation_type,
                            reason=reason,
                        )

                if links:
                    logger.info("发现 %d 条记忆关联（来源: %s）", len(links), fact_content[:30])

            except Exception as e:
                logger.debug("记忆关联发现失败: %s", e)

    def _detect_conflict(
        self, old_content: str, new_content: str,
    ) -> dict | None:
        """检测两条记忆是否存在冲突（内容更新/矛盾）。

        使用 LLM 判断，失败时返回 None（回退到简单的强化行为）。

        Args:
            old_content: 旧记忆内容。
            new_content: 新记忆内容。

        Returns:
            冲突检测结果 dict，包含 is_conflicting、resolution 等字段。
            检测失败时返回 None。
        """
        if not self._conflict_prompt:
            return None

        try:
            prompt = f"旧记忆：{old_content}\n新记忆：{new_content}"
            raw = self._llm.generate(
                system_prompt=self._conflict_prompt,
                user_prompt=prompt,
                temperature=0.1,
            )
            cleaned = self._clean_json_response(raw)
            data = json.loads(cleaned)
            return data
        except Exception as e:
            logger.debug("冲突检测失败，回退到简单强化: %s", e)
            return None
