"""
Pipeline 步骤实现

将 ChatEngine.chat_stream() 的硬编码流水线拆分为独立的 PipelineStep 子类。
每个步骤的 execute() 方法包含与原始代码完全相同的逻辑，只是从 PipelineContext 读/写数据。
"""

from __future__ import annotations

import logging
import random
import time
import uuid
from typing import Any

from core.pipeline import PipelineContext, PipelineStep

logger = logging.getLogger(__name__)


# ── Step 0: 文件解析 ───────────────────────────────


class FileParsingStep(PipelineStep):
    """解析用户附加的文件，注入文件内容到用户输入。"""

    name = "file_parsing"
    priority = 5

    def __init__(self, settings: Any):
        self._settings = settings

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        if not ctx.file_paths:
            return ctx

        from pathlib import Path
        from core.file_parser import parse_file

        new_file_contents: list[dict] = []
        for fp in ctx.file_paths:
            parsed = parse_file(Path(fp), max_chars=self._settings.file_content_max_chars)
            if parsed:
                new_file_contents.append(parsed.to_dict())
                logger.info("已解析文件: %s (%d 字符)", parsed.filename, parsed.char_count)

        if new_file_contents:
            file_names = ", ".join(f["filename"] for f in new_file_contents)
            ctx.user_input = f"[分享文件: {file_names}] {ctx.user_input}"
            ctx.file_contents = new_file_contents
            ctx.active_file_contents = new_file_contents
            ctx.has_new_files = True
            ctx.active_file_round = ctx.round_count

        return ctx

    def should_skip(self, ctx: PipelineContext) -> bool:
        return not ctx.file_paths


# ── Step 0.5: 文件追问粘性 ──────────────────────────


class FileFollowupStep(PipelineStep):
    """检测用户是否在追问刚才的文件，保持文件上下文粘性。"""

    name = "file_followup"
    priority = 7

    def __init__(self, settings: Any):
        self._settings = settings

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        if ctx.has_new_files or not ctx.active_file_contents:
            return ctx

        sticky_rounds = int(getattr(self._settings, "file_followup_sticky_rounds", 6))
        if ctx.round_count - ctx.active_file_round <= sticky_rounds:
            from core.file_grounding import FileGroundingService
            if FileGroundingService.should_route_to_active_file(ctx.user_input, ctx.active_file_contents):
                ctx.file_contents = ctx.active_file_contents
        else:
            ctx.active_file_contents = []

        return ctx


# ── Step 1: 情绪检测 ───────────────────────────────


class EmotionDetectionStep(PipelineStep):
    """检测用户情绪并生成指导。"""

    name = "emotion_detection"
    priority = 10

    def __init__(self, emotion_detector: Any):
        self._detector = emotion_detector

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        ctx.emotion_state = self._detector.detect(ctx.user_input)
        ctx.emotion_guidance = self._detector.get_guidance(ctx.emotion_state)
        return ctx


# ── Step 2: 纠错检测 ───────────────────────────────


class CorrectionDetectionStep(PipelineStep):
    """检测用户是否正确纠正了 AI 的记忆。"""

    name = "correction_detection"
    priority = 15

    def __init__(self, memory_corrector: Any):
        self._corrector = memory_corrector

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        if self._corrector.detect_correction_intent(ctx.user_input):
            correction = self._corrector.extract_correction(
                ctx.user_input, ctx.recalled_memories,
            )
            if correction.action in ("update", "delete"):
                self._corrector.apply_correction(correction)
                ctx.correction_hint = (
                    "对方刚刚纠正了你的一项记忆，请自然地承认并在后续对话中使用正确信息。"
                    "不要过度道歉。"
                )
                ctx.correction_applied = True
                logger.info(
                    "检测到纠错意图: %s → %s",
                    correction.memory_id[:8],
                    correction.action,
                )
        return ctx


# ── Step 3: 记忆检索 ───────────────────────────────


class MemoryRetrievalStep(PipelineStep):
    """情绪追踪 + 情绪记忆持久化 + 话题检测 + 长期记忆检索。"""

    name = "memory_retrieval"
    priority = 20

    def __init__(
        self,
        emotion_tracker: Any,
        long_term: Any,
        topic_tracker: Any,
        graph: Any,
    ):
        self._emotion_tracker = emotion_tracker
        self._long_term = long_term
        self._topic_tracker = topic_tracker
        self._graph = graph

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        # 情绪追踪快照
        es = ctx.emotion_state
        self._emotion_tracker.record(
            emotion=es.emotion,
            intensity=es.intensity,
            round_num=ctx.round_count,
            reasoning=es.reasoning,
        )
        trend = self._emotion_tracker.analyze()
        ctx.emotion_trend = trend
        if trend.guidance:
            ctx.emotion_guidance = (
                ctx.emotion_guidance + "\n" + trend.guidance
                if ctx.emotion_guidance else trend.guidance
            )

        # 情绪记忆持久化
        if es.is_nontrivial:
            self._persist_emotion_memory(ctx)

        # 纠错提示注入
        if ctx.correction_hint:
            ctx.emotion_guidance = (
                ctx.emotion_guidance + "\n" + ctx.correction_hint
                if ctx.emotion_guidance else ctx.correction_hint
            )

        # 话题检测
        self._topic_tracker.record(ctx.user_input)
        topic_result = self._topic_tracker.detect()
        ctx.topic_result = topic_result
        ctx.current_topic = topic_result.topic

        # 长期记忆检索
        retrieved = self._long_term.retrieve(
            ctx.user_input,
            graph=self._graph,
            current_topic=ctx.current_topic,
        )
        ctx.retrieved_memories = retrieved

        # 构造 RecalledMemory 列表
        from memory.models import RecalledMemory
        recalled = []
        for mem in retrieved:
            source = "vector"
            if mem.get("graph_linked"):
                source = "graph"
            elif mem.get("source") in ("keyword", "time_order"):
                source = mem["source"]
            recalled.append(RecalledMemory(
                memory_id=mem["id"],
                content_preview=mem["content"][:60],
                category=mem.get("category", "fact"),
                score=round(mem.get("score", 0.0), 3),
                source=source,
            ))
        ctx.recalled_memories = recalled

        return ctx

    def _persist_emotion_memory(self, ctx: PipelineContext) -> None:
        """将非 trivial 情绪状态写入长期记忆。"""
        es = ctx.emotion_state
        if not es or not es.is_nontrivial:
            return

        now = int(time.time())
        thirty_days = 30 * 86400
        try:
            from memory.models import MemoryRecord, Session
            from sqlmodel import select

            with Session(self._long_term._db_engine) as session:
                statement = (
                    select(MemoryRecord)
                    .where(
                        MemoryRecord.user_id == self._long_term._user_id,
                        MemoryRecord.category == "opinion",
                        MemoryRecord.content.like(f"[情绪记录] 用户感到 {es.emotion}%"),
                        (now - MemoryRecord.created_at) < thirty_days,
                    )
                    .order_by(MemoryRecord.created_at.desc())
                    .limit(1)
                )
                existing = session.exec(statement).first()

            if existing is not None:
                self._long_term.strengthen(existing.id)
                logger.debug("情绪记忆强化: %s (已有同类记录)", es.emotion)
                return
        except Exception as e:
            logger.debug("情绪去重查询失败，继续创建新记录: %s", e)

        memory_content = (
            f"[情绪记录] 用户感到 {es.emotion}"
            f"（强度 {es.intensity:.1f}），因为 {es.reasoning}"
        )
        fact = {
            "id": str(uuid.uuid4()),
            "content": memory_content,
            "category": "opinion",
            "importance": 0.5,
            "keywords": [es.emotion, "情绪"],
        }
        self._long_term.write_async([fact])
        logger.info("情绪记忆写入: %s (强度 %.1f)", es.emotion, es.intensity)


# ── Step 4: 主动回忆 ───────────────────────────────


class ActiveRecallStep(PipelineStep):
    """每 8-12 轮随机触发一次沉睡记忆的主动回忆。"""

    name = "active_recall"
    priority = 25

    def __init__(self, long_term: Any):
        self._long_term = long_term

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        if (
            ctx.round_count - ctx.last_recall_round >= random.randint(8, 12)
            and ctx.retrieved_memories
        ):
            ctx.last_recall_round = ctx.round_count
            dormant = self._long_term.get_dormant_memories(
                min_days=14, min_importance=0.6, limit=3,
            )
            if dormant:
                pick = random.choice(dormant)
                ctx.dormant_picked = pick
                ctx.retrieved_memories.append({
                    "id": pick["id"],
                    "content": pick["content"],
                    "category": pick["category"],
                    "importance": pick["importance"],
                    "score": 0.0,
                })
        return ctx


# ── Step 5: 上下文构建 ─────────────────────────────


class ContextBuildingStep(PipelineStep):
    """构建发给 LLM 的完整 messages 数组。"""

    name = "context_building"
    priority = 30

    def __init__(
        self,
        context_builder: Any,
        personality: Any,
        topic_tracker: Any,
        determine_scene: Any,
        get_scene_additions: Any,
    ):
        self._context_builder = context_builder
        self._personality = personality
        self._topic_tracker = topic_tracker
        self._determine_scene = determine_scene
        self._get_scene_additions = get_scene_additions

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        # 性格参数
        personality_additions = self._personality.get_persona_additions()

        # 场景化人格
        topic_suggested_scene = self._topic_tracker.suggested_scene()
        trend = ctx.emotion_trend
        dominant_emotion = trend.dominant_emotion if trend else ""
        consecutive_negative = trend.consecutive_negative if trend else 0
        emotion_scene = self._determine_scene(
            dominant_emotion=dominant_emotion,
            consecutive_negative=consecutive_negative,
            user_input=ctx.user_input,
        )
        if emotion_scene != "casual":
            scene_name = emotion_scene
        else:
            scene_name = topic_suggested_scene
        scene_additions = self._get_scene_additions(scene_name)
        personality_additions = (
            personality_additions + "\n" + scene_additions
            if personality_additions
            else scene_additions
        )
        ctx.personality_additions = personality_additions
        ctx.scene_name = scene_name

        # 构建上下文
        ctx.context = self._context_builder.build(
            ctx.user_input,
            ctx.retrieved_memories,
            emotion_guidance=ctx.emotion_guidance,
            round_count=ctx.round_count,
            personality_additions=personality_additions,
            file_contents=ctx.file_contents if ctx.file_contents else None,
        )
        return ctx


# ── Step 6: LLM 生成 ───────────────────────────────


class LLMGenerationStep(PipelineStep):
    """调用 LLM 生成回复（流式或文件防幻觉模式）。"""

    name = "llm_generation"
    priority = 40

    def __init__(self, llm_client: Any, file_grounding: Any):
        self._llm = llm_client
        self._file_grounding = file_grounding

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        stream_temp = 0.0 if ctx.file_contents else None
        reply = ""

        try:
            if ctx.file_contents:
                reply = self._file_grounding.generate_file_grounded_reply(
                    user_input=ctx.user_input,
                    file_contents=ctx.file_contents,
                )
                ctx.is_file_grounded = True
            else:
                for chunk in self._llm.generate_messages_stream(
                    messages=ctx.context.messages,
                    temperature=stream_temp,
                ):
                    reply += chunk
        except Exception as e:
            reply = f"（生成失败: {e}）"
            ctx.generation_failed = True

        if not reply.strip():
            reply = "..."
            ctx.generation_failed = True

        ctx.reply = reply
        return ctx


# ── Step 7: 回复人类化 ─────────────────────────────


class HumanizeReplyStep(PipelineStep):
    """把 LLM 回复收尾成更自然的人类聊天风格。"""

    name = "humanize_reply"
    priority = 45

    def __init__(
        self,
        depth_enhancer: Any,
        variety_enhancer: Any,
        short_term: Any,
    ):
        self._depth_enhancer = depth_enhancer
        self._variety_enhancer = variety_enhancer
        self._short_term = short_term

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        reply = ctx.reply
        if ctx.is_file_grounded or ctx.generation_failed:
            ctx.final_reply = reply
            return ctx

        recent_turns = self._short_term.get_recent_turns(3)
        follow_up = None
        if self._depth_enhancer.should_deepen_conversation(ctx.user_input, recent_turns):
            follow_up = self._depth_enhancer.suggest_follow_up(ctx.user_input, recent_turns)

        final = self._variety_enhancer.enhance_response(
            reply,
            stream_safe=True,
            extra_follow_up=follow_up,
        )

        # 如果不是流式模式，返回完整回复；否则仅当以原 reply 开头时才追加 suffix
        # 非文件场景保持原逻辑
        ctx.final_reply = final
        return ctx


# ── Step 8: 短期记忆存储 ───────────────────────────


class ShortTermStorageStep(PipelineStep):
    """存入短期记忆 + 对话历史 + 性格演化。"""

    name = "short_term_storage"
    priority = 50

    def __init__(self, short_term: Any, conv_store: Any, personality: Any):
        self._short_term = short_term
        self._conv_store = conv_store
        self._personality = personality

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        self._short_term.add_turn(ctx.user_input, ctx.final_reply or ctx.reply)
        self._conv_store.add_message(ctx.conversation_id, "user", ctx.user_input)
        self._conv_store.add_message(ctx.conversation_id, "assistant", ctx.final_reply or ctx.reply)

        # 性格微演化
        es = ctx.emotion_state
        self._personality.record_interaction(
            ctx.user_input,
            ctx.final_reply or ctx.reply,
            emotion_state=(
                {"emotion": es.emotion, "intensity": es.intensity}
                if hasattr(es, "emotion") else None
            ),
        )
        return ctx


# ── Step 9: 记忆访问强化 ───────────────────────────


class MemoryTrackingStep(PipelineStep):
    """异步标记本次检索命中的记忆（access_count + 1）。"""

    name = "memory_tracking"
    priority = 55

    def __init__(self, long_term: Any):
        self._long_term = long_term

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        if ctx.context and ctx.context.retrieved_memory_ids:
            self._long_term.track_access(ctx.context.retrieved_memory_ids)
        return ctx


# ── Step 10: 对话摘要 ──────────────────────────────


class SummarizationStep(PipelineStep):
    """当短期记忆达到 80% 容量时触发对话摘要写入。"""

    name = "summarization"
    priority = 60

    def __init__(self, summarizer: Any, short_term: Any, long_term: Any):
        self._summarizer = summarizer
        self._short_term = short_term
        self._long_term = long_term

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        if (
            self._summarizer.should_summarize(
                self._short_term.turn_count, self._short_term.max_rounds,
            )
            and ctx.round_count - ctx.last_summary_round >= 5
        ):
            ctx.last_summary_round = ctx.round_count
            ctx.should_summarize = True
            all_turns = self._short_term.get_recent_turns()
            turns_to_summarize = all_turns[: len(all_turns) // 2]
            if turns_to_summarize:
                summary_text = self._summarizer.summarize(turns_to_summarize)
                if summary_text:
                    self._long_term.write_async([{
                        "id": str(uuid.uuid4()),
                        "content": f"[对话摘要] {summary_text}",
                        "category": "summary",
                        "importance": 0.4,
                        "created_at": int(time.time()),
                        "last_access": int(time.time()),
                        "access_count": 0,
                    }])
        return ctx


# ── Step 11: 记忆裁决 ──────────────────────────────


class MemoryJudgmentStep(PipelineStep):
    """触发记忆裁决：从近期对话中提取有价值的信息写入长期记忆。"""

    name = "memory_judgment"
    priority = 70

    def __init__(self, memory_judge: Any, short_term: Any):
        self._memory_judge = memory_judge
        self._short_term = short_term

    def execute(self, ctx: PipelineContext) -> PipelineContext:
        if self._memory_judge.should_trigger(ctx.user_input, ctx.round_count):
            ctx.should_trigger_memory_judge = True
            recent_turns = self._short_term.get_recent_turns(3)
            self._memory_judge.judge_async(recent_turns)
        return ctx
