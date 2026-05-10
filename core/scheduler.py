"""
知屿 (Zhiyu) 定时主动消息模块

在 CLI 模式下，根据时间间隔、亲密度和记忆状态，主动发送关怀消息。
支持的定时消息类型：
- 早安问候（每日首次启动时）
- 晚安问候（夜晚时段）
- 久未联系提醒（超过 N 天未互动）
- 记忆纪念日（基于事件类记忆的时间）
- 里程碑祝贺（互动次数达到整百）
- 情绪关怀（连续负面情绪时主动关心）

Phase 7 升级：从模板化升级为 LLM 生成个性化消息。

注意：此模块仅在 CLI 模式下生效，Web 模式不适合主动推送。
"""

import json
import logging
import random
import time
from datetime import datetime, timedelta
from typing import Any

from core.personality import PersonalityEngine
from core.emotion_tracker import EmotionTracker
from memory.long_term import LongTermMemory
from memory.graph import MemoryGraph

logger = logging.getLogger(__name__)


class ProactiveMessenger:
    """主动消息管理器。

    根据时间、亲密度、记忆状态和情绪趋势，判断是否应该发送主动消息。
    支持模板回退和 LLM 生成两种模式。

    Args:
        personality: 性格引擎实例。
        ltm: 长期记忆实例。
        graph: 记忆图谱实例（可选，用于生成更个性化的消息）。
        emotion_tracker: 情绪追踪器实例（可选，用于情绪关怀）。
        llm_client: LLM 客户端实例（可选，用于 LLM 生成消息）。
    """

    # 时间段定义（小时）
    MORNING_START = 6
    MORNING_END = 10
    EVENING_START = 21
    EVENING_END = 23

    # 久未联系阈值（天）
    STALE_DAYS = 7

    # 里程碑检查点
    MILESTONES = [50, 100, 200, 500, 1000]

    def __init__(
        self,
        personality: PersonalityEngine,
        ltm: LongTermMemory,
        graph: MemoryGraph | None = None,
        emotion_tracker: EmotionTracker | None = None,
        llm_client: Any | None = None,
    ) -> None:
        self._personality = personality
        self._ltm = ltm
        self._graph = graph
        self._emotion_tracker = emotion_tracker
        self._llm = llm_client
        self._last_greeting_type: str | None = None
        # 启动时从累计互动数恢复已过的里程碑，避免每次启动重复触发
        self._last_milestone: int = 0
        for m in self.MILESTONES:
            if personality.profile.total_interactions >= m:
                self._last_milestone = m
        self._pending_proactive_display: dict | None = None

    def check_and_generate(self) -> dict[str, Any] | None:
        """检查是否应该发送主动消息，并生成消息内容。

        优先级：里程碑 > 久未联系 > 情绪关怀 > 早安 > 晚安 > 记忆纪念日

        Returns:
            如果需要发送消息，返回 {"type": str, "content": str, "reason": str}；
            否则返回 None。
        """
        now = datetime.now()
        hour = now.hour
        profile = self._personality.profile

        # 新用户先建立自然对话，不做任何主动打扰。
        if profile.total_interactions < 10:
            return None

        # 1. 里程碑祝贺
        milestone_msg = self._check_milestone(profile)
        if milestone_msg:
            return milestone_msg

        # 2. 检查久未联系
        stale_msg = self._check_stale_user(now)
        if stale_msg:
            return stale_msg

        # 3. 情绪关怀
        care_msg = self._check_emotion_care()
        if care_msg:
            return care_msg

        # 4. 早安问候
        if self.MORNING_START <= hour < self.MORNING_END:
            if self._last_greeting_type != "morning":
                self._last_greeting_type = "morning"
                return self._generate_greeting("morning", now)

        # 5. 晚安问候
        elif self.EVENING_START <= hour < self.EVENING_END:
            if self._last_greeting_type != "evening":
                self._last_greeting_type = "evening"
                return self._generate_greeting("evening", now)

        # 6. 记忆纪念日
        memory_msg = self._check_memory_anniversary(now)
        if memory_msg:
            return memory_msg

        # 7. 好奇心消息（Phase 12）
        curiosity_msg = self._check_curiosity()
        if curiosity_msg:
            return curiosity_msg

        # 白天时段重置问候标记
        if 10 <= hour < 21:
            self._last_greeting_type = None

        return None

    def _check_milestone(self, profile: Any) -> dict[str, Any] | None:
        """检查是否达到互动里程碑。"""
        interactions = profile.total_interactions

        for milestone in self.MILESTONES:
            if interactions >= milestone and self._last_milestone < milestone:
                self._last_milestone = milestone
                return {
                    "type": "milestone",
                    "content": f"哇，我们已经聊了 {milestone} 轮了！谢谢你一直以来的陪伴，真的很开心能和你说话。",
                    "reason": f"互动里程碑：{milestone} 轮",
                }

        return None

    def _check_stale_user(self, now: datetime) -> dict[str, Any] | None:
        """检查用户是否久未联系。"""
        profile = self._personality.profile

        # 新用户（互动 < 10 次）不做久未联系提醒
        if profile.total_interactions < 10:
            return None

        # 计算距上次互动的时间（通过档案更新时间估算）
        try:
            last_update = datetime.fromisoformat(profile.updated_at)
            days_since = (now - last_update).days
        except (ValueError, TypeError):
            return None

        if days_since >= self.STALE_DAYS:
            # 尝试 LLM 生成个性化消息
            content = self._try_llm_proactive_message("stale", days_since)
            if not content:
                templates = [
                    f"好久不见！已经有 {days_since} 天没聊天了，最近怎么样？",
                    f"已经 {days_since} 天没听到你的消息了，一切都好吗？",
                    f"有些想你了——上次聊天还是 {days_since} 天前呢。",
                ]
                content = random.choice(templates)

            return {
                "type": "stale_reminder",
                "content": content,
                "reason": f"用户 {days_since} 天未互动",
            }
        return None

    def _check_emotion_care(self) -> dict[str, Any] | None:
        """检查是否需要发送情绪关怀消息。"""
        if not self._emotion_tracker:
            return None

        trend = self._emotion_tracker.analyze()
        if trend.needs_extra_care:
            dominant = trend.dominant_emotion
            consecutive = trend.consecutive_negative

            content = self._try_llm_proactive_message("emotion_care", consecutive, dominant)
            if not content:
                templates = [
                    "你最近是不是遇到了什么不开心的事？如果愿意的话，可以跟我说说，我一直都在。",
                    "感觉你最近心情不太好，不用勉强自己，想聊什么都可以。",
                ]
                content = random.choice(templates)

            return {
                "type": "emotion_care",
                "content": content,
                "reason": f"连续 {consecutive} 轮负面情绪（主导: {dominant}）",
            }

        return None

    def _try_llm_proactive_message(self, msg_type: str, *args) -> str:
        """尝试使用 LLM 生成个性化主动消息。

        Args:
            msg_type: 消息类型。
            *args: 类型相关的参数。

        Returns:
            生成的消息文本，失败时返回空字符串。
        """
        if not self._llm:
            return ""

        try:
            if msg_type == "stale":
                days = args[0] if args else 7
                # 获取一些记忆作为上下文
                memories = self._ltm.get_dormant_memories(min_days=max(days - 3, 1), min_importance=0.5, limit=3)
                memory_context = ""
                if memories:
                    memory_context = "\n".join(f"- {m['content']}" for m in memories)
                    memory_context = f"\n\n你们之前的一些共同记忆：\n{memory_context}"

                prompt = (
                    f"你已经和用户 {days} 天没有聊天了。"
                    f"请生成一条自然温暖的问候消息（一句话，不要太长）。"
                    f"不要说「好久不见」，要更自然。"
                    f"{memory_context}"
                )

            elif msg_type == "emotion_care":
                consecutive = args[0] if args else 3
                dominant = args[1] if len(args) > 1 else "sadness"

                emotion_labels = {
                    "sadness": "难过/低落",
                    "anger": "生气/不满",
                    "anxiety": "焦虑/紧张",
                    "loneliness": "孤独",
                }
                emotion_desc = emotion_labels.get(dominant, "情绪不好")

                prompt = (
                    f"用户已经连续 {consecutive} 轮情绪不太好（{emotion_desc}）。"
                    f"请生成一句温柔的关心消息。"
                    f"要求：简短自然，不要说教，不要给建议，只是单纯表达关心。"
                )
            else:
                return ""

            raw = self._llm.generate(
                system_prompt="你是知屿，一个温暖贴心的 AI 陪伴者。请生成一条主动消息。",
                user_prompt=prompt,
                temperature=0.7,
            )
            content = raw.strip()
            # 清理可能的引号包裹
            if content.startswith('"') and content.endswith('"'):
                content = content[1:-1]
            if content.startswith("「") and content.endswith("」"):
                content = content[1:-1]

            if len(content) > 100:
                content = content[:100].rsplit("。", 1)[0] + "。"

            return content

        except Exception as e:
            logger.debug("LLM 生成主动消息失败: %s", e)
            return ""

    def _generate_greeting(
        self, greeting_type: str, now: datetime,
    ) -> dict[str, Any]:
        """生成问候消息。"""
        profile = self._personality.profile

        # 尝试 LLM 生成个性化问候
        content = self._try_llm_greeting(greeting_type, now, profile)
        if content:
            return {
                "type": greeting_type,
                "content": content,
                "reason": f"{'早安' if greeting_type == 'morning' else '晚安'}问候（LLM 生成）",
            }

        # 回退到模板
        warm = profile.intimacy > 0.5

        if greeting_type == "morning":
            weekday_names = ["一", "二", "三", "四", "五", "六", "日"]
            weekday = weekday_names[now.weekday()]
            templates_warm = [
                f"早上好呀～今天是周{weekday}，新的一天开始了！有什么想聊的吗？",
                f"早安！周{weekday}愉快～希望你今天一切顺利 ☀️",
                f"早上好！又是元气满满的一天呢 ☀️",
            ]
            templates_normal = [
                f"早上好，今天是周{weekday}。",
                f"早安。",
            ]
            templates = templates_warm if warm else templates_normal

        else:  # evening
            templates_warm = [
                "晚安～今天辛苦了，早点休息吧 🌙",
                "夜深了呢，记得早点休息，晚安 🌙",
                "晚安！希望你今晚睡个好觉 💤",
            ]
            templates_normal = [
                "晚安，时间不早了，早点休息。",
                "晚安。",
            ]
            templates = templates_warm if warm else templates_normal

        return {
            "type": greeting_type,
            "content": random.choice(templates),
            "reason": f"{'早安' if greeting_type == 'morning' else '晚安'}问候（亲密度 {profile.intimacy:.2f}）",
        }

    def _try_llm_greeting(
        self, greeting_type: str, now: datetime, profile: Any,
    ) -> str:
        """尝试使用 LLM 生成个性化问候。"""
        if not self._llm or profile.intimacy < 0.3:
            return ""  # 亲密度低时不使用 LLM，用模板即可

        try:
            if greeting_type == "morning":
                weekday_names = ["一", "二", "三", "四", "五", "六", "日"]
                weekday = weekday_names[now.weekday()]
                prompt = f"生成一句早安问候，今天是周{weekday}。一句话，自然温暖。"
            else:
                prompt = "生成一句晚安问候，温馨关怀。一句话。"

            # 加入记忆上下文
            memories = self._ltm.get_dormant_memories(min_days=3, min_importance=0.6, limit=2)
            if memories:
                memory_hint = "、".join(m["content"][:20] for m in memories)
                prompt += f"\n可以适当提及：{memory_hint}"

            raw = self._llm.generate(
                system_prompt="你是知屿，一个温暖贴心的 AI 陪伴者。请生成问候语。",
                user_prompt=prompt,
                temperature=0.7,
            )
            content = raw.strip()
            if content.startswith('"') and content.endswith('"'):
                content = content[1:-1]

            if len(content) > 80:
                content = content[:80].rsplit("。", 1)[0] + "。"

            return content

        except Exception as e:
            logger.debug("LLM 生成问候失败: %s", e)
            return ""

    def _check_memory_anniversary(self, now: datetime) -> dict[str, Any] | None:
        """检查是否有记忆纪念日（事件类记忆的周年）。"""
        thirty_days_ago = int((now - timedelta(days=30)).timestamp())
        memories = self._ltm.list_all(category="event")

        for m in memories:
            created = datetime.fromtimestamp(m["created_at"])
            # 检查是否正好是周年（同月同日，不同年）
            if (created.month == now.month and created.day == now.day
                    and created.year != now.year):
                years = now.year - created.year
                return {
                    "type": "anniversary",
                    "content": f"突然想起来，{m['content']}——到今天已经{years}年了！时间过得真快呀。",
                    "reason": f"记忆纪念日: {m['content'][:30]}",
                }

        return None

    def _check_curiosity(self) -> dict[str, Any] | None:
        """基于记忆好奇心的主动消息（Phase 12）。

        两种场景：
        1. 沉睡记忆好奇 — 3-30 天未访问、importance≥0.6 的记忆
        2. 情绪回访 — 48 小时内有高强度情绪记录
        """
        # 场景 1: 沉睡记忆好奇
        dormant = self._ltm.get_dormant_memories(
            min_days=3, min_importance=0.6, limit=5,
        )
        try:
            has_dormant = dormant is not None and len(dormant) > 0
        except (TypeError, AttributeError):
            has_dormant = False
        if has_dormant:
            pick = random.choice(dormant)
            content = self._compose_curiosity_msg(pick["content"])
            if content:
                return {
                    "type": "curiosity",
                    "content": content,
                    "reason": f"沉睡记忆好奇: {pick['content'][:30]}",
                }

        # 场景 2: 情绪回访
        return self._check_emotion_followup()

    def _check_emotion_followup(self) -> dict[str, Any] | None:
        """48 小时内如有高强度情绪记录，生成回访关心。"""
        try:
            from memory.models import MemoryRecord, Session
            from memory.models import get_engine
            from config import get_runtime_db_path

            now = int(time.time())
            two_days_ago = now - 172800
            engine = get_engine(get_runtime_db_path())

            with Session(engine) as session:
                from sqlmodel import select as _select
                statement = (
                    _select(MemoryRecord)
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

            emotion = "低落"
            for label in ("焦虑", "难过", "生气", "孤独", "anxiety", "sadness", "anger", "loneliness"):
                if label in record.content:
                    emotion = label
                    break

            if self._llm:
                try:
                    prompt = (
                        f"用户之前情绪不太好（{emotion}）。"
                        f"现在已经过了一段时间，你想知道 ta 现在怎么样了。"
                        f"请生成一句很轻的关心，不要直接提'上次你难过'。一句话，15-25字。"
                    )
                    raw = self._llm.generate(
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
                "content": "今天感觉怎么样？",
                "reason": f"情绪回访: 此前检测到{emotion}",
            }
        except Exception as e:
            logger.debug("情绪回访检查失败: %s", e)
            return None

    def _compose_curiosity_msg(self, memory_text: str) -> str:
        """LLM 生成好奇心消息。"""
        if not memory_text:
            return ""

        if self._llm:
            try:
                prompt = (
                    f"你想起之前聊过的一件事：{memory_text}\n\n"
                    f"你因为好奇，想知道后续怎么样了。"
                    f"生成一句自然的主动消息（15-30字），"
                    f"不要用'突然想起来'开头。"
                )
                raw = self._llm.generate(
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

    def get_proactive_context(self) -> str:
        """获取主动消息的上下文注入文本。

        如果有主动消息要发，返回要注入到对话开头的文本。
        否则返回空字符串。

        Returns:
            上下文文本或空字符串。
        """
        msg = self.check_and_generate()
        if msg:
            logger.info(
                "主动消息 [%s]: %s（原因: %s）",
                msg["type"], msg["content"][:50], msg["reason"],
            )
            # 只返回给引擎注入的内部提示（不在终端显示）
            self._pending_proactive_display = msg
            return f"\n\n[系统提示: 请自然地以以下内容开头回复]\n{msg['content']}"
        self._pending_proactive_display = None
        return ""
