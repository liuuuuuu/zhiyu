"""
知屿 (Zhiyu) 对话引擎

封装完整的单轮对话流水线，作为 CLI / Web / API 的统一后端。
每个引擎实例对应一个用户，管理该用户的全部状态。

流水线：
  用户输入 → 情感检测 → 记忆检索 → 主动回忆 → 上下文构建
  → LLM 流式生成 → 短期记忆 → 对话历史 → 性格演化 → 记忆裁决
"""

import logging
import random
import time
import uuid
from collections.abc import Generator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, TYPE_CHECKING

from config import Settings
from config import get_runtime_db_path
from core.file_grounding import FileGroundingService
from core.identifiers import normalize_user_id
from memory.models import RecalledMemory
from memory.models import register_user

if TYPE_CHECKING:
    from providers.base import BaseLLMProvider

logger = logging.getLogger(__name__)


@dataclass
class ChatResult:
    """单轮对话的完整结果。"""

    reply: str
    round_count: int
    retrieved_memory_ids: list[str] = field(default_factory=list)
    emotion: str = ""
    emotion_intensity: float = 0.0
    conversation_id: str = ""
    recalled_memories: list[RecalledMemory] = field(default_factory=list)


class ChatEngine:
    """知屿对话引擎。

    将 main.py / web.py 中重复的对话流水线统一到这里。
    每个实例绑定一个 user_id，管理该用户的全部组件和状态。

    支持两种构建方式：
    1. 传统路径：ChatEngine(settings, user_id="default") — 自动创建所有子组件。
    2. 容器路径：ChatEngine.from_container(container, user_id=...) — 从 DI 容器注入。
    3. 显式注入：ChatEngine(settings, llm_client=..., short_term=..., ...) — 显式传入各组件。

    Args:
        settings: 全局配置。
        user_id: 用户唯一标识。
        provider: 可选的 LLM Provider（新路径）。
        **kwargs: 显式注入的子组件。
    """

    def __init__(
        self,
        settings: Settings,
        user_id: str = "default",
        provider: "BaseLLMProvider | None" = None,
        # 显式注入的子组件（全部可选，向后兼容）
        llm_client: Any = None,
        short_term: Any = None,
        long_term: Any = None,
        embedding_guard: Any = None,
        context_builder: Any = None,
        file_grounding: Any = None,
        emotion_detector: Any = None,
        graph: Any = None,
        memory_judge: Any = None,
        summarizer: Any = None,
        personality: Any = None,
        emotion_tracker: Any = None,
        topic_tracker: Any = None,
        depth_enhancer: Any = None,
        variety_enhancer: Any = None,
        memory_corrector: Any = None,
        conv_store: Any = None,
    ) -> None:
        self.settings = settings
        self.user_id = normalize_user_id(user_id)
        register_user(get_runtime_db_path(), self.user_id, source="chat_engine")

        # ── LLM 客户端（分层路由：本地做轻活，云端做重活）──
        if llm_client is not None:
            self._llm = llm_client
        else:
            from core.llm_client import LLMClient
            self._llm = LLMClient(provider if provider is not None else settings)

        # 尝试创建本地优先的 LLM 客户端（用于情绪/话题/摘要等轻任务）
        self._llm_local = self._llm  # 默认 fallback
        try:
            from providers.router import LayeredRouter
            from providers.ollama import OllamaProvider

            # 如果主 provider 已经是路由器，直接用它
            if isinstance(self._llm.provider, LayeredRouter):
                local_prov = self._llm.provider
            else:
                local_ollama = OllamaProvider(model="qwen3.5:4b")
                local_prov = LayeredRouter(local=local_ollama, cloud=self._llm.provider)

            from core.llm_client import LLMClient
            # 本地优先客户端：默认路由到本地
            self._llm_local = LLMClient(local_prov)
            logger.info("分层路由已启用: 本地=qwen3.5:4b, 云端=%s",
                        getattr(self._llm.provider, 'model',
                                getattr(self._llm.provider, '_model', 'deepseek')))
        except Exception as e:
            logger.info("分层路由未启用（本地模型不可用）: %s", e)

        # ── 短期记忆 ──────────────────────────────────
        if short_term is not None:
            self._short_term = short_term
        else:
            from memory.short_term import ShortTermMemory
            self._short_term = ShortTermMemory()

        # ── 长期记忆 ──────────────────────────────────
        if long_term is not None:
            self._long_term = long_term
        else:
            from memory.long_term import LongTermMemory
            self._long_term = LongTermMemory(self._llm, user_id=user_id)

        # ── Embedding 降级守护 ────────────────────────
        if embedding_guard is not None:
            self._embedding_guard = embedding_guard
        else:
            from memory.embedding_guard import EmbeddingGuard
            self._embedding_guard = EmbeddingGuard(
                llm_client=self._llm,
                db_engine=self._long_term._db_engine,
                user_id=user_id,
            )
            self._long_term.set_embedding_guard(self._embedding_guard)

        # ── 上下文构建器 ──────────────────────────────
        if context_builder is not None:
            self._context_builder = context_builder
        else:
            from core.context_builder import ContextBuilder
            self._context_builder = ContextBuilder(self._short_term)

        # ── 文件防幻觉服务 ────────────────────────────
        if file_grounding is not None:
            self._file_grounding = file_grounding
        else:
            self._file_grounding = FileGroundingService(self._llm, self.settings)

        # ── 情绪检测器（本地模型，高频轻任务）──
        if emotion_detector is not None:
            self._emotion_detector = emotion_detector
        else:
            from core.emotion import EmotionDetector
            self._emotion_detector = EmotionDetector(self._llm_local)

        # ── 记忆图谱 ──────────────────────────────────
        if graph is not None:
            self._graph = graph
        else:
            from memory.graph import MemoryGraph
            self._graph = MemoryGraph(user_id=user_id)

        # ── 记忆裁决器 ────────────────────────────────
        if memory_judge is not None:
            self._memory_judge = memory_judge
        else:
            from core.memory_judge import MemoryJudge
            self._memory_judge = MemoryJudge(self._llm, self._long_term, graph=self._graph)

        # ── 对话摘要器（本地模型，隐私友好）──
        if summarizer is not None:
            self._summarizer = summarizer
        else:
            from core.summarizer import ConversationSummarizer
            self._summarizer = ConversationSummarizer(self._llm_local)

        # ── 性格引擎 ──────────────────────────────────
        if personality is not None:
            self._personality = personality
        else:
            from core.personality import PersonalityEngine
            self._personality = PersonalityEngine(user_id=user_id)
        from core.personality import determine_scene, get_scene_additions
        self._determine_scene = determine_scene
        self._get_scene_additions = get_scene_additions

        # ── 情绪追踪器 ────────────────────────────────
        if emotion_tracker is not None:
            self._emotion_tracker = emotion_tracker
        else:
            from core.emotion_tracker import EmotionTracker
            self._emotion_tracker = EmotionTracker()

        # ── 话题追踪器（本地模型，高频轻任务）──
        if topic_tracker is not None:
            self._topic_tracker = topic_tracker
        else:
            from core.topic_tracker import TopicTracker
            self._topic_tracker = TopicTracker(self._llm_local)
        self._current_topic: str | None = None

        # ── 对话深度增强器 ────────────────────────────
        if depth_enhancer is not None:
            self._depth_enhancer = depth_enhancer
        else:
            from core.conversation_depth import ConversationDepthEnhancer
            self._depth_enhancer = ConversationDepthEnhancer(self._llm)

        if variety_enhancer is not None:
            self._variety_enhancer = variety_enhancer
        else:
            from core.conversation_depth import ResponseVarietyEnhancer
            self._variety_enhancer = ResponseVarietyEnhancer()

        # ── 记忆纠错器 ────────────────────────────────
        if memory_corrector is not None:
            self._memory_corrector = memory_corrector
        else:
            from memory.correction import MemoryCorrector
            self._memory_corrector = MemoryCorrector(self._llm, self._long_term)
        self._correction_hint: str = ""

        # ── 对话存储 ──────────────────────────────────
        if conv_store is not None:
            self._conv_store = conv_store
        else:
            from memory.conversation import ConversationStore
            self._conv_store = ConversationStore(get_runtime_db_path(), user_id=user_id)

        # ── 会话状态 ──────────────────────────────────
        self._round_count = 0
        self._last_summary_round = 0
        self._last_recall_round = 0
        self._conversation_id: str | None = None
        self._last_recalled: list[RecalledMemory] = []

        # 文件会话粘性
        self._active_file_contents: list[dict[str, Any]] = []
        self._active_file_round: int = 0

        logger.info("ChatEngine 初始化完成 (user_id=%s)", user_id)

    @classmethod
    def from_container(cls, container, user_id: str = "default"):
        """从 ServiceContainer 构建 ChatEngine。

        Args:
            container: ServiceContainer 实例。
            user_id: 用户唯一标识。

        Returns:
            已组装的 ChatEngine 实例。
        """
        return container.resolve("engine", user_id=user_id)

    # ── 公共接口 ──────────────────────────────────

    def _get_file_grounding_service(self) -> FileGroundingService:
        """获取文件防幻觉服务（兼容测试中 __new__ 构造的未初始化实例）。"""
        service = getattr(self, "_file_grounding", None)
        if service is not None:
            return service

        class _TmpSettings:
            file_grounding_top_k = 6
            file_grounding_min_evidence = 2
            file_grounding_quote_max_chars = 120

        return FileGroundingService(getattr(self, "_llm", None), getattr(self, "settings", _TmpSettings()))

    def chat(
        self,
        user_input: str,
        file_paths: list[str] | None = None,
    ) -> ChatResult:
        """同步对话（非流式），返回完整结果。"""
        reply = ""
        for chunk in self.chat_stream(user_input, file_paths=file_paths):
            reply += chunk
        return ChatResult(
            reply=reply,
            round_count=self._round_count,
            retrieved_memory_ids=[],
            conversation_id=self._conversation_id or "",
            recalled_memories=self._last_recalled,
        )

    def chat_stream(
        self,
        user_input: str,
        file_paths: list[str] | None = None,
    ) -> Generator[str, None, None]:
        """Streaming chat using Pipeline orchestration.

        Three phases:
        1. Pre-pipeline: file parsing -> emotion -> correction -> memory retrieval -> context building
        2. LLM streaming generation (inline, yield chunks)
        3. Post-pipeline: humanize -> short-term storage -> memory tracking -> summarization -> judgment
        """
        if not user_input.strip():
            return

        self._init_conversation()
        self._round_count += 1
        round_count = self._round_count
        conv_id = self._conversation_id

        # ── 构建 PipelineContext ──
        from core.pipeline import PipelineContext

        ctx = PipelineContext(
            user_input=user_input,
            user_id=self.user_id,
            file_paths=file_paths or [],
            conversation_id=conv_id or "",
            round_count=round_count,
            last_summary_round=self._last_summary_round,
            last_recall_round=self._last_recall_round,
            active_file_contents=self._active_file_contents,
            active_file_round=self._active_file_round,
            recalled_memories=self._last_recalled,
        )

        # ── Phase 1: Pre-pipeline ──
        pipeline = self._get_or_build_pipeline()
        ctx = pipeline.run(ctx)

        # 同步引擎状态
        self._current_topic = ctx.current_topic
        self._last_recalled = ctx.recalled_memories
        self._active_file_contents = ctx.active_file_contents
        self._active_file_round = ctx.active_file_round

        if ctx.generation_failed:
            yield ctx.reply
            self._round_count -= 1
            return

        # ── Phase 2: LLM 流式生成 ──
        reply = ctx.reply  # 文件场景可能已有回复

        if ctx.reply:
            # 文件防幻觉路径：reply 已在 LLMGenerationStep 中生成
            yield reply
        else:
            # 流式生成
            stream_temp = 0.0 if ctx.file_contents else None
            try:
                for chunk in self._llm.generate_messages_stream(
                    messages=ctx.context.messages,
                    temperature=stream_temp,
                ):
                    reply += chunk
                    yield chunk
            except Exception as e:
                reply = f"（生成失败: {e}）"
                yield reply
                self._round_count -= 1
                return

        if not reply.strip():
            reply = "..."
            yield reply
            self._round_count -= 1
            return

        ctx.reply = reply

        # ── Phase 3: Post-pipeline ──
        self._run_post_pipeline(ctx, reply)

        # 同步引擎状态
        self._last_summary_round = ctx.last_summary_round
        self._last_recall_round = ctx.last_recall_round

    def _get_or_build_pipeline(self):
        """构建并缓存管道实例。"""
        if not hasattr(self, '_pipeline'):
            from core.pipeline import Pipeline
            from core.pipeline_steps import (
                FileParsingStep, FileFollowupStep,
                EmotionDetectionStep, CorrectionDetectionStep,
                MemoryRetrievalStep, ActiveRecallStep,
                ContextBuildingStep, LLMGenerationStep,
            )
            from core.personality import determine_scene, get_scene_additions

            self._pipeline = Pipeline([
                FileParsingStep(self.settings),
                FileFollowupStep(self.settings),
                EmotionDetectionStep(self._emotion_detector),
                CorrectionDetectionStep(self._memory_corrector),
                MemoryRetrievalStep(
                    self._emotion_tracker,
                    self._long_term,
                    self._topic_tracker,
                    self._graph,
                ),
                ActiveRecallStep(self._long_term),
                ContextBuildingStep(
                    self._context_builder,
                    self._personality,
                    self._topic_tracker,
                    determine_scene,
                    get_scene_additions,
                ),
                LLMGenerationStep(self._llm, self._file_grounding),
            ])
        return self._pipeline

    def _run_post_pipeline(self, ctx, reply: str) -> None:
        """执行后处理管道：人类化 → 存储 → 强化 → 摘要 → 裁决。"""
        from core.pipeline_steps import (
            HumanizeReplyStep, ShortTermStorageStep,
            MemoryTrackingStep, SummarizationStep, MemoryJudgmentStep,
        )

        # 人类化
        humanize = HumanizeReplyStep(
            self._depth_enhancer, self._variety_enhancer, self._short_term,
        )
        ctx = humanize.execute(ctx)

        final_reply = ctx.final_reply or reply

        # 流式输出人类化追加内容
        # (streaming 已在 chat_stream 中处理，这里仅更新状态)

        # 短暂存储
        ShortTermStorageStep(
            self._short_term, self._conv_store, self._personality,
        ).execute(ctx)

        # 记忆强化
        MemoryTrackingStep(self._long_term).execute(ctx)

        # 摘要
        ctx = SummarizationStep(
            self._summarizer, self._short_term, self._long_term,
        ).execute(ctx)

        # 裁决
        MemoryJudgmentStep(self._memory_judge, self._short_term).execute(ctx)

        self._last_summary_round = ctx.last_summary_round

    @staticmethod
    def _clean_json_payload(text: str) -> str:
        """兼容包装：委托 FileGroundingService。"""
        return FileGroundingService.clean_json_payload(text)

    @staticmethod
    def _validate_file_evidence(
        evidence: list[dict[str, Any]],
        file_contents: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """兼容包装：委托 FileGroundingService。"""
        return FileGroundingService.validate_file_evidence(evidence, file_contents)

    def _generate_file_grounded_reply(
        self,
        user_input: str,
        file_contents: list[dict[str, Any]],
        base_messages: list[dict[str, str]],
    ) -> str:
        """兼容包装：具体逻辑委托 FileGroundingService。"""
        _ = base_messages  # 保留参数签名，避免外部调用破坏。
        return self._get_file_grounding_service().generate_file_grounded_reply(user_input, file_contents)

    def _finalize_human_reply(
        self,
        reply: str,
        user_input: str,
        recent_turns: list[dict],
    ) -> str:
        """把回复收尾成更自然的人类聊天风格。"""
        follow_up = None
        if self._depth_enhancer.should_deepen_conversation(user_input, recent_turns):
            follow_up = self._depth_enhancer.suggest_follow_up(user_input, recent_turns)

        return self._variety_enhancer.enhance_response(
            reply,
            stream_safe=True,
            extra_follow_up=follow_up,
        )

    @staticmethod
    def _is_overview_request(query: str) -> bool:
        """兼容包装：委托 FileGroundingService。"""
        return FileGroundingService.is_overview_request(query)

    @staticmethod
    def _fallback_preview_from_chunks(
        candidate_chunks: list[dict[str, Any]],
        file_contents: list[dict[str, Any]],
    ) -> str:
        """兼容包装：委托 FileGroundingService。"""
        return FileGroundingService.fallback_preview_from_chunks(candidate_chunks, file_contents)

    @staticmethod
    def _extract_query_keywords(query: str) -> list[str]:
        """兼容包装：委托 FileGroundingService。"""
        return FileGroundingService.extract_query_keywords(query)

    @staticmethod
    def _should_route_to_active_file(
        query: str,
        active_file_contents: list[dict[str, Any]],
    ) -> bool:
        """兼容包装：委托 FileGroundingService。"""
        return FileGroundingService.should_route_to_active_file(query, active_file_contents)

    @staticmethod
    def _chunk_file_content(
        filename: str,
        content: str,
        chunk_lines: int = 40,
        overlap_lines: int = 10,
    ) -> list[dict[str, Any]]:
        """兼容包装：委托 FileGroundingService。"""
        return FileGroundingService.chunk_file_content(filename, content, chunk_lines, overlap_lines)

    def _select_relevant_file_chunks(
        self,
        query: str,
        file_contents: list[dict[str, Any]],
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        """兼容包装：委托 FileGroundingService。"""
        return self._get_file_grounding_service().select_relevant_file_chunks(query, file_contents, top_k=top_k)

    def new_conversation(self) -> dict:
        """开始新对话，重置短期记忆和会话状态。"""
        self._short_term.clear()
        self._round_count = 0
        self._last_summary_round = 0
        self._last_recall_round = 0
        self._current_topic = None
        self._active_file_contents = []
        self._active_file_round = 0
        self._topic_tracker.reset()
        conv_id = self._conv_store.create_conversation(
            title=f"对话 {datetime.now().strftime('%m/%d %H:%M')}"
        )
        self._conversation_id = conv_id
        # 启动 Embedding 后台健康检查（首次调用后自动跳过重复启动）
        self._embedding_guard.start_background_check()
        return {"conversation_id": conv_id, "memory_count": self._long_term.total_count}

    def record_proactive_message(self, message: str, msg_type: str = "proactive") -> str:
        """将主动消息写入会话上下文，避免后续对话出现断档。

        Returns:
            写入后的 conversation_id。
        """
        if not message.strip():
            return self._conversation_id or ""

        self._init_conversation()
        conv_id = self._conversation_id or ""

        # 用系统标记作为 question，确保短期记忆格式保持一致。
        self._short_term.add_turn(f"[主动消息:{msg_type}]", message)
        if conv_id:
            self._conv_store.add_message(conv_id, "assistant", message)
        return conv_id

    # ── 记忆管理 ──────────────────────────────────

    def list_memories(self, category: str | None = "") -> list[dict]:
        """列出记忆。"""
        cat = category.strip() if category else None
        return self._long_term.list_all(cat)

    def search_memories(self, keyword: str) -> list[dict]:
        """搜索记忆。"""
        all_mems = self._long_term.list_all()
        kw = keyword.lower()
        return [m for m in all_mems if kw in m["content"].lower()]

    def delete_memory(self, memory_id: str) -> bool:
        """删除记忆。"""
        return self._long_term.delete_by_id(memory_id)

    def export_memories(self) -> dict:
        """导出记忆。"""
        from memory.portability import export_memories
        from pathlib import Path

        filepath = Path(get_runtime_db_path()).parent / f"zhiyu_memories_{self.user_id}.json"
        return export_memories(self._long_term, filepath)

    def import_memories(self) -> dict:
        """导入记忆。"""
        from memory.portability import import_memories
        from pathlib import Path

        filepath = Path(get_runtime_db_path()).parent / f"zhiyu_memories_{self.user_id}.json"
        return import_memories(self._long_term, filepath)

    # ── 统计 ──────────────────────────────────────

    def get_personality_stats(self) -> dict:
        """获取性格统计。"""
        return self._personality.get_stats()

    def get_memory_stats(self) -> dict:
        """获取记忆统计。"""
        memories = self._long_term.list_all()
        total = len(memories)
        if total == 0:
            return {"total": 0}

        cat_counts: dict[str, int] = {}
        cat_importance: dict[str, list[float]] = {}
        for m in memories:
            cat = m["category"]
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            cat_importance.setdefault(cat, []).append(m["importance"])

        high = sum(1 for m in memories if m["importance"] >= 0.8)
        mid = sum(1 for m in memories if 0.5 <= m["importance"] < 0.8)
        low = sum(1 for m in memories if m["importance"] < 0.5)
        active = sum(1 for m in memories if m["access_count"] > 0)

        return {
            "total": total,
            "categories": {
                cat: {"count": count, "avg_importance": sum(cat_importance[cat]) / len(cat_importance[cat])}
                for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1])
            },
            "importance": {"high": high, "mid": mid, "low": low},
            "active": active,
        }

    def list_conversations(self, limit: int = 15) -> list[dict]:
        """列出历史对话。"""
        return self._conv_store.list_conversations(limit=limit)

    def get_conversation_messages(self, conversation_id: str) -> list[dict]:
        """获取会话的所有消息。"""
        return self._conv_store.get_messages(conversation_id)

    def get_graph_data(self) -> dict:
        """获取记忆图谱数据（供可视化使用）。"""
        return self._graph.get_graph_data()

    def list_corrections(self, limit: int = 20) -> list[dict]:
        """列出纠错记录。"""
        return self._long_term.list_corrections(limit)

    def update_memory(self, memory_id: str, new_content: str) -> bool:
        """更新记忆内容。"""
        return self._long_term.update_content(memory_id, new_content)

    def get_emotion_trend(self) -> dict:
        """获取当前情绪趋势分析。"""
        trend = self._emotion_tracker.analyze()
        return {
            "trend": trend.trend.value,
            "dominant_emotion": trend.dominant_emotion,
            "consecutive_negative": trend.consecutive_negative,
            "consecutive_positive": trend.consecutive_positive,
            "avg_intensity": trend.avg_intensity,
            "window_size": trend.window_size,
            "needs_extra_care": trend.needs_extra_care,
            "guidance": trend.guidance,
        }

    # ── 生命周期 ──────────────────────────────────

    def run_forget_decay(self) -> int:
        """执行遗忘衰减，返回被淘汰的数量。"""
        return self._long_term.forget_decay()

    def shutdown(self) -> None:
        """关闭引擎，释放资源。"""
        self._embedding_guard.stop_background_check()
        self._long_term.shutdown()
        logger.info("ChatEngine 已关闭 (user_id=%s)", self.user_id)

    # ── 内部 ──────────────────────────────────────

    def _init_conversation(self) -> None:
        """初始化或恢复当前会话。"""
        if self._conversation_id is None:
            conv_id = self._conv_store.create_conversation(
                title=f"对话 {datetime.now().strftime('%m/%d %H:%M')}"
            )
            self._conversation_id = conv_id

    def _persist_emotion_memory(self, emotion_state) -> None:
        """将非 trivial 情绪状态写入长期记忆。

        28 天内同类型情绪不重复写入，改为强化已有记录。
        查询条件：category=opinion，内容以 [情绪记录] 开头，且包含相同情绪名。
        """
        if not emotion_state or not emotion_state.is_nontrivial:
            return

        now = int(time.time())
        thirty_days = 30 * 86400

        # 查是否有 30 天内的同类情绪记录
        try:
            from memory.models import MemoryRecord, Session
            from sqlmodel import select

            with Session(self._long_term._db_engine) as session:
                statement = (
                    select(MemoryRecord)
                    .where(
                        MemoryRecord.user_id == self._user_id,
                        MemoryRecord.category == "opinion",
                        MemoryRecord.content.like(f"[情绪记录] 用户感到 {emotion_state.emotion}%"),
                        (now - MemoryRecord.created_at) < thirty_days,
                    )
                    .order_by(MemoryRecord.created_at.desc())
                    .limit(1)
                )
                existing = session.exec(statement).first()

            if existing is not None:
                # 同类情绪 30 天内已记录，强化旧记录
                self._long_term.strengthen(existing.id)
                logger.debug(
                    "情绪记忆强化: %s (已有同类记录)",
                    emotion_state.emotion,
                )
                return
        except Exception as e:
            logger.debug("情绪去重查询失败，继续创建新记录: %s", e)

        # 新建情绪记忆
        memory_content = (
            f"[情绪记录] 用户感到 {emotion_state.emotion}"
            f"（强度 {emotion_state.intensity:.1f}），"
            f"因为 {emotion_state.reasoning}"
        )

        fact = {
            "id": str(uuid.uuid4()),
            "content": memory_content,
            "category": "opinion",
            "importance": 0.5,
            "keywords": [emotion_state.emotion, "情绪"],
        }
        self._long_term.write_async([fact])
        logger.info(
            "情绪记忆写入: %s (强度 %.1f)",
            emotion_state.emotion,
            emotion_state.intensity,
        )

    def _find_conversation_continuation(self) -> str | None:
        """检查上次对话是否有未完结的话题，生成延续性问候。

        Returns:
            延续性问候语，或 None 表示无需延续。
        """
        convs = self._conv_store.list_conversations(limit=1)
        if not convs:
            return None

        msgs = self._conv_store.get_messages(convs[0]["id"])
        if not msgs or len(msgs) < 4:
            return None

        # 看最后 6 条消息中用户是否提了未完结的话题
        last_turns = msgs[-6:]
        for i in range(len(last_turns) - 1):
            msg = last_turns[i]
            if msg.get("role") != "user":
                continue
            content = msg.get("content", "")

            # 跳过系统标记消息（如 [分享文件:xxx]、[主动消息:xxx]）
            if content.startswith("["):
                continue

            # 检测问句或话题性内容
            has_question = any(m in content for m in ("？", "?", "呢", "吗", "吧", "什么", "怎么", "为什么"))
            if not has_question and len(content) < 15:
                continue

            # 检查是否有助理的回复跟进
            has_reply = any(
                last_turns[j].get("role") == "assistant" and j > i
                for j in range(len(last_turns))
            )

            preview = content[:50]

            # 有话题但没正式聊完 → LLM 生成自然延续
            llm = getattr(self, "_llm", None)
            if llm:
                try:
                    prompt = (
                        f"上次对话中用户提到：{preview}\n\n"
                        f"现在新一轮对话开始了，你想自然地接上这个话题。"
                        f"生成一句简短的开场白（10-20字），"
                        f"要像自然想起一样，不要用'上次你说'或'之前'这类词。"
                    )
                    raw = llm.generate(
                        system_prompt="你是知屿，一个温暖贴心的 AI 陪伴者。你记得你们聊过什么。",
                        user_prompt=prompt,
                        temperature=0.7,
                    )
                    text = raw.strip().strip('"「」"').strip()
                    if text:
                        return text[:80]
                except Exception:
                    pass

            # LLM 失败时的模板回退
            return f"对了，你之前说的{preview[:24]}，后来怎么样了？"

        return None

    def _get_recent_emotion_summary(self) -> str | None:
        """查询近期情绪记忆，生成情绪感知的问候提示。

        Returns:
            情绪感知的问候语片段，或 None 表示无需特殊处理。
        """
        try:
            now = int(time.time())
            two_days = 172800  # 48h
            from memory.models import MemoryRecord, Session
            from sqlmodel import select

            with Session(self._long_term._db_engine) as session:
                statement = (
                    select(MemoryRecord)
                    .where(
                        MemoryRecord.user_id == self._user_id,
                        MemoryRecord.content.like("[情绪记录]%"),
                        MemoryRecord.created_at >= now - two_days,
                    )
                    .order_by(MemoryRecord.created_at.desc())
                    .limit(5)
                )
                records = session.exec(statement).all()

            if not records:
                return None

            # 统计各情绪出现次数和最高强度
            emotion_count: dict[str, int] = {}
            for r in records:
                for e in ("joy", "sadness", "anxiety", "anger", "loneliness", "love", "confusion"):
                    if f"感到 {e}" in r.content:
                        emotion_count[e] = emotion_count.get(e, 0) + 1
                        break

            if not emotion_count:
                return None

            # 找出主导情绪
            dominant = max(emotion_count, key=emotion_count.get)

            # 负面情绪 — 温柔关心
            if dominant in ("sadness", "anxiety", "anger", "loneliness"):
                llm = getattr(self, "_llm", None)
                if llm:
                    try:
                        prompt = (
                            f"用户昨天情绪不太好（{dominant}）。"
                            f"现在新的一天开始了，生成一句温暖的问候（10-20字），"
                            f"不要直接提'昨天'或具体情绪，就是很自然的关心。"
                        )
                        raw = llm.generate(
                            system_prompt="你是知屿，一个温暖贴心的陪伴者。",
                            user_prompt=prompt,
                            temperature=0.7,
                        )
                        text = raw.strip().strip('"「」"').strip()
                        if text:
                            return text[:60]
                    except Exception:
                        pass
                return "今天怎么样？感觉还好吗？"

            # 积极情绪 — 延续好心情
            if dominant in ("joy", "love") and emotion_count.get(dominant, 0) >= 2:
                return "看来心情不错呢～今天也想和你聊聊天"

            return None

        except Exception as e:
            logger.debug("情绪记忆查询失败: %s", e)
            return None

    def get_greeting(self) -> str:
        """生成个性化的开场问候语。

        根据时间、上次对话间隔、情绪历史和沉睡记忆生成。

        Returns:
            个性化问候语字符串。
        """
        from datetime import datetime as _dt

        hour = _dt.now().hour
        conversations = self._conv_store.list_conversations(limit=2)

        # 时间问候
        if hour < 6:
            time_greet = "还没睡呀"
        elif hour < 9:
            time_greet = "早安"
        elif hour < 12:
            time_greet = "上午好"
        elif hour < 14:
            time_greet = "中午好"
        elif hour < 18:
            time_greet = "下午好"
        elif hour < 22:
            time_greet = "晚上好"
        else:
            time_greet = "夜深了"

        # Phase 11: 话题延续 — 检查上次对话是否有未完结的话题
        if len(conversations) >= 1:
            # Phase 12: 情绪感知问候 — 优先级高于话题延续
            emotion_greet = self._get_recent_emotion_summary()
            if emotion_greet:
                return f"{time_greet}~ {emotion_greet}"

            continuation = self._find_conversation_continuation()
            if continuation:
                return f"{time_greet}~ {continuation}"
            # 上次对话已有记录，说明是回访
            return f"{time_greet}~ 很高兴又见到你了 ✨"

        # 检查是否有沉睡记忆（暗示有历史但换了新对话）
        dormant = self._long_term.get_dormant_memories(min_days=7, min_importance=0.6, limit=1)
        if dormant:
            return f"{time_greet}~ 我还记得之前我们聊过的那些事呢，今天想聊点什么？"

        # 情绪趋势参考
        trend = self._emotion_tracker.analyze()
        if trend.needs_extra_care:
            return f"{time_greet}~ 今天怎么样？我在这里陪着你。"

        # 默认
        greetings = [
            f"{time_greet}~ 今天有什么想聊的吗？",
            f"{time_greet}~ 来找我聊天了呀",
            f"{time_greet}~ 有什么新鲜事想分享吗？",
        ]
        return greetings[hash(str(self.user_id) + str(hour)) % len(greetings)]
