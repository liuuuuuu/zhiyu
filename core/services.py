"""
知屿服务注册

定义所有核心组件的依赖关系和生命周期。
使用 ServiceContainer 进行管理。
"""

import logging

from config import Settings
from config import get_runtime_db_path
from core.container import ServiceContainer, ServiceDefinition

logger = logging.getLogger(__name__)


def create_default_container(
    settings: Settings,
    provider: "BaseLLMProvider | None" = None,
) -> ServiceContainer:
    """创建带有所有默认服务注册的容器。

    服务分为两层：
    - singleton: 无用户状态的共享服务（LLMClient、EmotionDetector 等）
    - per_user: 按用户隔离的服务（LongTermMemory、PersonalityEngine 等）

    Args:
        settings: 全局配置。
        provider: 可选的 LLM Provider，若为 None 则从 Settings 创建。

    Returns:
        已注册所有服务的 ServiceContainer。
    """
    from providers.base import BaseLLMProvider

    container = ServiceContainer()

    # ── Level 0: 基础配置 ──────────────────────────

    container.register("settings", ServiceDefinition(lambda _c: settings))
    container.register("provider", ServiceDefinition(lambda _c: provider))

    # ── 领域配置（从 legacy Settings 加载）──
    from configs.loaders import (
        load_llm_config, load_embedding_config,
        load_memory_config, load_file_config, load_proactive_config,
    )

    container.register("llm_config", ServiceDefinition(
        lambda c: load_llm_config(c.resolve("settings")),
    ))
    container.register("embedding_config", ServiceDefinition(
        lambda c: load_embedding_config(c.resolve("settings")),
    ))
    container.register("memory_config", ServiceDefinition(
        lambda c: load_memory_config(c.resolve("settings")),
    ))
    container.register("file_config", ServiceDefinition(
        lambda c: load_file_config(c.resolve("settings")),
    ))
    container.register("proactive_config", ServiceDefinition(
        lambda c: load_proactive_config(c.resolve("settings")),
    ))

    # ── Level 1: 无状态单例 ────────────────────────

    def _create_llm_client(c: ServiceContainer):
        from core.llm_client import LLMClient

        prov = c.resolve("provider")
        if prov is not None:
            return LLMClient(prov)
        return LLMClient(c.resolve("settings"))

    container.register("llm_client", ServiceDefinition(_create_llm_client))

    container.register("emotion_detector", ServiceDefinition(
        lambda c: _create_emotion_detector(c.resolve("llm_client")),
    ))

    container.register("summarizer", ServiceDefinition(
        lambda c: _create_summarizer(c.resolve("llm_client")),
    ))

    container.register("depth_enhancer", ServiceDefinition(
        lambda c: _create_depth_enhancer(c.resolve("llm_client")),
    ))

    container.register("variety_enhancer", ServiceDefinition(
        lambda c: _create_variety_enhancer(),
    ))

    container.register("file_grounding", ServiceDefinition(
        lambda c: _create_file_grounding(
            c.resolve("llm_client"), c.resolve("file_config"),
        ),
    ))

    container.register("tool_registry", ServiceDefinition(
        lambda c: _create_tool_registry(
            c.resolve("llm_client"), c.resolve("settings"),
        ),
    ))

    # ── Level 2: per_user 服务 ─────────────────────

    container.register("short_term", ServiceDefinition(
        lambda c, uid=None: _create_short_term(c.resolve("memory_config")),
        lifetime="per_user",
    ))

    container.register("context_builder", ServiceDefinition(
        lambda c, uid=None: _create_context_builder(
            c.resolve("short_term", user_id=uid),
            c.resolve("memory_config"),
        ),
        lifetime="per_user",
    ))

    container.register("long_term", ServiceDefinition(
        lambda c, uid=None: _create_long_term(
            c.resolve("llm_client"), uid,
            c.resolve("memory_config"),
        ),
        lifetime="per_user",
    ))

    container.register("embedding_guard", ServiceDefinition(
        lambda c, uid=None: _create_embedding_guard(
            c.resolve("llm_client"),
            c.resolve("long_term", user_id=uid),
            uid,
        ),
        lifetime="per_user",
    ))

    container.register("graph", ServiceDefinition(
        lambda c, uid=None: _create_graph(uid),
        lifetime="per_user",
    ))

    container.register("memory_judge", ServiceDefinition(
        lambda c, uid=None: _create_memory_judge(
            c.resolve("llm_client"),
            c.resolve("long_term", user_id=uid),
            c.resolve("graph", user_id=uid),
        ),
        lifetime="per_user",
    ))

    container.register("personality", ServiceDefinition(
        lambda c, uid=None: _create_personality(uid),
        lifetime="per_user",
    ))

    container.register("emotion_tracker", ServiceDefinition(
        lambda c, uid=None: _create_emotion_tracker(),
        lifetime="per_user",
    ))

    container.register("topic_tracker", ServiceDefinition(
        lambda c, uid=None: _create_topic_tracker(c.resolve("llm_client")),
        lifetime="per_user",
    ))

    container.register("memory_corrector", ServiceDefinition(
        lambda c, uid=None: _create_memory_corrector(
            c.resolve("llm_client"),
            c.resolve("long_term", user_id=uid),
        ),
        lifetime="per_user",
    ))

    container.register("conv_store", ServiceDefinition(
        lambda c, uid=None: _create_conv_store(uid),
        lifetime="per_user",
    ))

    # ── Level 3: ChatEngine ────────────────────────

    container.register("engine", ServiceDefinition(
        lambda c, uid=None: _create_engine(c, uid),
        lifetime="per_user",
    ))

    return container


# ── 工厂函数 ──────────────────────────────────────

def _create_emotion_detector(llm_client):
    from core.emotion import EmotionDetector
    return EmotionDetector(llm_client)


def _create_summarizer(llm_client):
    from core.summarizer import ConversationSummarizer
    return ConversationSummarizer(llm_client)


def _create_depth_enhancer(llm_client):
    from core.conversation_depth import ConversationDepthEnhancer
    return ConversationDepthEnhancer(llm_client)


def _create_variety_enhancer():
    from core.conversation_depth import ResponseVarietyEnhancer
    return ResponseVarietyEnhancer()


def _create_file_grounding(llm_client, file_config):
    from core.file_grounding import FileGroundingService
    return FileGroundingService(llm_client, file_config)


def _create_short_term(memory_config=None):
    from memory.short_term import ShortTermMemory
    if memory_config:
        return ShortTermMemory(max_rounds=memory_config.short_term_max_rounds)
    return ShortTermMemory()


def _create_context_builder(short_term, memory_config=None):
    from core.context_builder import ContextBuilder
    return ContextBuilder(short_term, memory_config=memory_config)


def _create_long_term(llm_client, user_id, memory_config=None):
    from memory.long_term import LongTermMemory
    return LongTermMemory(llm_client, user_id=user_id, memory_config=memory_config)


def _create_embedding_guard(llm_client, long_term, user_id):
    from memory.embedding_guard import EmbeddingGuard
    guard = EmbeddingGuard(
        llm_client=llm_client,
        db_engine=long_term._db_engine,
        user_id=user_id,
    )
    long_term.set_embedding_guard(guard)
    return guard


def _create_graph(user_id):
    from memory.graph import MemoryGraph
    return MemoryGraph(user_id=user_id)


def _create_memory_judge(llm_client, long_term, graph):
    from core.memory_judge import MemoryJudge
    return MemoryJudge(llm_client, long_term, graph=graph)


def _create_personality(user_id):
    from core.personality import PersonalityEngine
    return PersonalityEngine(user_id=user_id)


def _create_emotion_tracker():
    from core.emotion_tracker import EmotionTracker
    return EmotionTracker()


def _create_topic_tracker(llm_client):
    from core.topic_tracker import TopicTracker
    return TopicTracker(llm_client)


def _create_memory_corrector(llm_client, long_term):
    from memory.correction import MemoryCorrector
    return MemoryCorrector(llm_client, long_term)


def _create_tool_registry(llm_client, settings):
    from tools.base import ToolRegistry
    from tools.file_tools import FileParseTool, FileSearchTool, FileGroundingTool
    from tools.web_search_tool import WebSearchTool

    registry = ToolRegistry()
    registry.register(FileParseTool(max_chars=settings.file_content_max_chars))
    registry.register(FileSearchTool(top_k=settings.file_grounding_top_k))
    registry.register(FileGroundingTool(llm_client=llm_client, settings=settings))
    registry.register(WebSearchTool())
    return registry


def _create_conv_store(user_id):
    from memory.conversation import ConversationStore
    return ConversationStore(get_runtime_db_path(), user_id=user_id)


def _create_engine(container: ServiceContainer, user_id: str):
    """从容器组装 ChatEngine，包括 PostInit 逻辑。"""
    from core.engine import ChatEngine
    from core.identifiers import normalize_user_id

    uid = normalize_user_id(user_id)

    # 解析所有依赖
    settings = container.resolve("settings")
    llm_client = container.resolve("llm_client")
    short_term = container.resolve("short_term", user_id=uid)
    long_term = container.resolve("long_term", user_id=uid)
    embedding_guard = container.resolve("embedding_guard", user_id=uid)
    context_builder = container.resolve("context_builder", user_id=uid)
    file_grounding = container.resolve("file_grounding")
    emotion_detector = container.resolve("emotion_detector")
    graph = container.resolve("graph", user_id=uid)
    memory_judge = container.resolve("memory_judge", user_id=uid)
    summarizer = container.resolve("summarizer")
    personality = container.resolve("personality", user_id=uid)
    emotion_tracker = container.resolve("emotion_tracker", user_id=uid)
    topic_tracker = container.resolve("topic_tracker", user_id=uid)
    depth_enhancer = container.resolve("depth_enhancer")
    variety_enhancer = container.resolve("variety_enhancer")
    memory_corrector = container.resolve("memory_corrector", user_id=uid)
    conv_store = container.resolve("conv_store", user_id=uid)

    return ChatEngine(
        settings=settings,
        user_id=uid,
        llm_client=llm_client,
        short_term=short_term,
        long_term=long_term,
        embedding_guard=embedding_guard,
        context_builder=context_builder,
        file_grounding=file_grounding,
        emotion_detector=emotion_detector,
        graph=graph,
        memory_judge=memory_judge,
        summarizer=summarizer,
        personality=personality,
        emotion_tracker=emotion_tracker,
        topic_tracker=topic_tracker,
        depth_enhancer=depth_enhancer,
        variety_enhancer=variety_enhancer,
        memory_corrector=memory_corrector,
        conv_store=conv_store,
    )
