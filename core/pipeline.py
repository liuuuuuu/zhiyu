"""
Pipeline 框架

将 chat_stream 的硬编码流水线拆分为独立的、可测试的、可组合的步骤。
每个步骤是 PipelineStep 的子类，Pipeline 按 priority 排序后顺序执行。

用法：
    pipeline = Pipeline([
        EmotionDetectionStep(detector),
        MemoryRetrievalStep(long_term, graph, topic_tracker),
        ...
    ])
    ctx = PipelineContext(user_input="你好", user_id="default")
    ctx = pipeline.run(ctx)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# ── PipelineContext ────────────────────────────────


@dataclass
class PipelineContext:
    """管道上下文：步骤间传递数据的载体。

    每个 PipelineStep 读/写此上下文中的字段。
    Pipeline.run() 按 priority 顺序调用各步骤的 execute(ctx)。
    """

    # ── 输入 ──
    user_input: str = ""
    user_id: str = "default"
    file_paths: list[str] = field(default_factory=list)
    conversation_id: str = ""

    # ── 文件解析 (step 0) ──
    file_contents: list[dict[str, Any]] = field(default_factory=list)
    has_new_files: bool = False

    # ── 情绪检测 (step 1) ──
    emotion_state: Any = None
    emotion_guidance: str = ""

    # ── 纠错检测 (step 2) ──
    correction_hint: str = ""
    correction_applied: bool = False

    # ── 情绪追踪 & 话题 (step 3a) ──
    emotion_trend: Any = None
    current_topic: str | None = None
    topic_result: Any = None

    # ── 记忆检索 (step 3) ──
    retrieved_memories: list[dict[str, Any]] = field(default_factory=list)
    recalled_memories: list[Any] = field(default_factory=list)

    # ── 主动回忆 (step 4) ──
    dormant_picked: dict[str, Any] | None = None

    # ── 上下文构建 (step 5) ──
    personality_additions: str = ""
    scene_name: str = "casual"
    context: Any = None  # BuiltContext

    # ── LLM 生成 (step 6) ──
    reply: str = ""
    is_file_grounded: bool = False
    generation_failed: bool = False

    # ── 人类化 (step 7) ──
    final_reply: str = ""

    # ── 短期存储 (step 8) ──
    # (无额外字段)

    # ── 记忆强化 (step 9) ──
    # (无额外字段)

    # ── 摘要 (step 10) ──
    should_summarize: bool = False

    # ── 记忆裁决 (step 11) ──
    should_trigger_memory_judge: bool = False

    # ── 引擎状态引用（用于保持精确兼容）──
    round_count: int = 0
    last_summary_round: int = 0
    last_recall_round: int = 0
    active_file_contents: list[dict[str, Any]] = field(default_factory=list)
    active_file_round: int = 0


# ── PipelineStep ───────────────────────────────────


class PipelineStep(ABC):
    """管道步骤抽象基类。

    每个步骤有 name（标识）、priority（排序）和 execute(ctx) 方法。
    子类可重写 should_skip(ctx) 实现条件跳过。
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """步骤名称（用于日志和调试）。"""
        ...

    @property
    def priority(self) -> int:
        """执行优先级（数值越小越先执行）。默认 50。"""
        return 50

    @abstractmethod
    def execute(self, ctx: PipelineContext) -> PipelineContext:
        """执行此步骤，修改上下文后返回。

        Args:
            ctx: 管道上下文（可能会被原地修改）。

        Returns:
            管道上下文（通常返回同一个对象，也可返回新对象）。
        """
        ...

    def should_skip(self, ctx: PipelineContext) -> bool:
        """是否跳过此步骤。默认不跳过。"""
        return False


# ── Pipeline ───────────────────────────────────────


class Pipeline:
    """按 priority 有序执行 PipelineStep 的编排器。

    步骤按 priority 升序排列。每一步的 execute(ctx) 依次调用。
    若步骤的 should_skip(ctx) 返回 True，则跳过。
    单步抛出异常时记录日志并继续执行后续步骤。
    """

    def __init__(self, steps: list[PipelineStep] | None = None):
        self._steps: list[PipelineStep] = []
        self._step_map: dict[str, PipelineStep] = {}
        if steps:
            for step in steps:
                self.add_step(step)

    def add_step(self, step: PipelineStep) -> None:
        """添加一个步骤并重新排序。"""
        self._steps.append(step)
        self._step_map[step.name] = step
        self._steps.sort(key=lambda s: s.priority)

    def remove_step(self, step_name: str) -> None:
        """按名称移除步骤。"""
        self._steps = [s for s in self._steps if s.name != step_name]
        self._step_map.pop(step_name, None)

    def get_step(self, step_name: str) -> PipelineStep | None:
        """按名称获取步骤。"""
        return self._step_map.get(step_name)

    @property
    def step_names(self) -> list[str]:
        """所有步骤名称（按执行顺序）。"""
        return [s.name for s in self._steps]

    def run(self, ctx: PipelineContext) -> PipelineContext:
        """执行所有步骤并按 priority 顺序修改上下文。

        Args:
            ctx: 初始管道上下文。

        Returns:
            处理后的管道上下文。
        """
        for step in self._steps:
            if step.should_skip(ctx):
                logger.debug("Pipeline 跳过步骤: %s", step.name)
                continue

            try:
                ctx = step.execute(ctx)
            except Exception as e:
                logger.error(
                    "Pipeline 步骤 '%s' 失败 (user=%s): %s",
                    step.name, ctx.user_id, e, exc_info=True,
                )
                # 继续执行后续步骤，不阻断整个管道

        return ctx
