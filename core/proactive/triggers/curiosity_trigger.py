"""基于记忆好奇心的主动消息触发器。

三种触发场景：
1. 沉睡记忆好奇 — 3-30 天未访问、importance≥0.6 的记忆
2. 情绪回访 — 48 小时内有高强度情绪记录，平复后关心
3. 话题延续 — 上次对话末尾有未完成的问句
"""

from __future__ import annotations

import random
import time
from typing import Any

from ..base_trigger import BaseTrigger


class CuriosityTrigger(BaseTrigger):
    """基于记忆好奇心的主动消息触发器。"""

    name = "curiosity"

    def check(self, messenger: Any) -> dict[str, Any] | None:
        # 1. 沉睡记忆好奇（核心）
        dormant = messenger._ltm.get_dormant_memories(
            min_days=3, min_importance=0.6, limit=5,
        )
        if dormant:
            pick = random.choice(dormant)
            content = self._compose_curiosity_msg(messenger, pick["content"])
            if content:
                return {
                    "type": "curiosity",
                    "content": content,
                    "reason": f"沉睡记忆好奇: {pick['content'][:30]}",
                    "memory_id": pick.get("id", ""),
                }

        # 2. 情绪回访
        followup = self._check_emotional_followup(messenger)
        if followup:
            return followup

        # 3. 话题延续
        continuation = self._check_topic_continuation(messenger)
        if continuation:
            return continuation

        return None

    def _check_emotional_followup(self, messenger: Any) -> dict[str, Any] | None:
        """48 小时内如有高强度情绪记录，生成回访关心。"""
        try:
            from memory.models import MemoryRecord, Session
            from sqlmodel import select

            now = int(time.time())
            two_days_ago = now - 172800  # 48h

            db_engine = messenger._ltm._db_engine

            # 查询 48h 内的高强度情绪记录，按创建时间倒序取最新一条
            with Session(db_engine) as session:
                statement = (
                    select(MemoryRecord)
                    .where(
                        MemoryRecord.content.like("[情绪记录]%"),
                        MemoryRecord.created_at >= two_days_ago,
                        MemoryRecord.importance >= 0.5,
                    )
                    .order_by(MemoryRecord.created_at.desc())
                    .limit(1)
                )
                record = session.exec(statement).first()

            if record is None:
                return None

            # 最近 30 分钟内已有回访记录则不重复发送
            thirty_min_ago = now - 1800
            with Session(db_engine) as session:
                recent_check = (
                    select(MemoryRecord)
                    .where(
                        MemoryRecord.content.like("[情绪回访]%"),
                        MemoryRecord.content.contains(record.id[:8]),
                        MemoryRecord.created_at >= thirty_min_ago,
                    )
                    .limit(1)
                )
                if session.exec(recent_check).first() is not None:
                    return None

            # 解析情绪类型
            emotion = "低落"
            for label in ("焦虑", "难过", "生气", "孤独", "anxiety", "sadness", "anger", "loneliness"):
                if label in record.content:
                    emotion = label
                    break

            llm = getattr(messenger, "_llm", None)
            if llm:
                try:
                    prompt = (
                        f"用户之前情绪不太好（{emotion}）。"
                        f"现在已经过了一段时间，你想知道 ta 现在怎么样了。"
                        f"请生成一句很轻的关心，不要直接提'上次你难过'，"
                        f"而是自然地问一声。一句话，15-25字。"
                    )
                    raw = llm.generate(
                        system_prompt="你是知屿，一个温暖贴心的 AI 陪伴者。",
                        user_prompt=prompt,
                        temperature=0.7,
                    )
                    content = raw.strip().strip('"「」').strip()
                    if content:
                        return {
                            "type": "curiosity",
                            "content": content[:80],
                            "reason": f"情绪回访: 此前检测到{emotion}",
                        }
                except Exception:
                    pass

            return {
                "type": "curiosity",
                "content": f"今天感觉怎么样？",
                "reason": f"情绪回访: 此前检测到{emotion}",
            }

        except Exception as e:
            import logging
            logging.getLogger(__name__).debug("情绪回访检查失败: %s", e)
            return None

    def _check_topic_continuation(self, messenger: Any) -> dict[str, Any] | None:
        """检查上次对话末尾是否有未完成的问句。"""
        try:
            conv_store = messenger._personality
            # 通过 messenger 访问用户的 conversation store
            # 先获取 engine 再拿 conv_store
            engine = getattr(messenger, "_engine", None)
            if engine is None:
                return None

            convs = engine.list_conversations(limit=1)
            if not convs:
                return None

            msgs = engine.get_conversation_messages(convs[0]["id"])
            if not msgs or len(msgs) < 4:
                return None

            last_turns = msgs[-6:]  # 检查最后 6 条消息
            for i in range(len(last_turns) - 1):
                msg = last_turns[i]
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    # 检测问句
                    if any(m in content for m in ("？", "?", "呢", "吗", "吧", "什么", "怎么", "为什么")):
                        # 检查后一条是否是 assistant 回答
                        if i + 1 < len(last_turns) and last_turns[i + 1].get("role") == "assistant":
                            continue  # 已经回答了，跳过
                        # 未回答的问句 — 可以自然延续
                        preview = content[:40]
                        llm = getattr(messenger, "_llm", None)
                        if llm:
                            try:
                                prompt = (
                                    f"用户上次问了这个问题但还没聊完：{content[:80]}"
                                    f"你现在想起来，想自然地接上这个话题。"
                                    f"生成一句自然的话，不要用'上次你说'这种开头。一句话。"
                                )
                                raw = llm.generate(
                                    system_prompt="你是知屿。",
                                    user_prompt=prompt,
                                    temperature=0.7,
                                )
                                text = raw.strip().strip('"「」').strip()
                                if text:
                                    return {
                                        "type": "curiosity",
                                        "content": text[:80],
                                        "reason": f"话题延续: {preview}",
                                    }
                            except Exception:
                                pass
                        return {
                            "type": "curiosity",
                            "content": f"对了，刚才想到你说的{preview}，我还有点好奇呢。",
                            "reason": f"话题延续: {preview}",
                        }
        except Exception as e:
            import logging
            logging.getLogger(__name__).debug("话题延续检查失败: %s", e)
            return None

    def _compose_curiosity_msg(self, messenger: Any, memory_text: str) -> str:
        """LLM 生成好奇心消息。"""
        if not memory_text:
            return ""

        llm = getattr(messenger, "_llm", None)
        if llm:
            try:
                prompt = (
                    f"你想起之前聊过的一件事：{memory_text}\n\n"
                    f"你因为好奇，想知道后续怎么样了。"
                    f"生成一句自然的主动消息（15-30字），"
                    f"内容要是具体的好奇而不是泛泛的关心。"
                    f"不要用'突然想起来'开头，要像真的在关心一样。"
                )
                raw = llm.generate(
                    system_prompt="你是知屿，一个温暖贴心的 AI 陪伴者。"
                                   "你记得用户说过的话，因为在乎所以想知道后续。",
                    user_prompt=prompt,
                    temperature=0.7,
                )
                content = raw.strip().strip('"「」').strip()
                if content:
                    return content[:100]
            except Exception:
                pass

        preview = memory_text[:30]
        return f"之前你说过{preview}，后来怎么样了呢？"
