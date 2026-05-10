"""
分层模型路由器

根据任务类型自动选择本地模型（隐私/高频/简单）或云端模型（复杂/长上下文）。
本地模型不可用时自动 fallback 到云端。
"""

from __future__ import annotations

import logging
from collections.abc import Generator

from providers.base import BaseLLMProvider

logger = logging.getLogger(__name__)

# ── 路由表：任务 → 首选后端 ────────────────────────

_ROUTE_TABLE: dict[str, str] = {
    "emotion_detection": "local",     # 简单 JSON 分类，高频，隐私
    "topic_detection": "local",       # 简单分类，高频
    "summarization": "local",         # 文本压缩，隐私敏感
    "memory_extraction": "local",     # 从对话提取事实，最高隐私需求
    "memory_judgment": "cloud",       # 复杂去重/冲突判断，需强推理
    "chat": "cloud",                  # 主对话，需最强模型
    "file_grounding": "cloud",        # 证据引用，需严格遵循指令
    "personality": "local",           # 性格参数调整，简单任务
    "recall_curation": "cloud",       # 主动回忆挑选，需理解上下文
}


class LayeredRouter(BaseLLMProvider):
    """双层模型路由器。

    持有 local + cloud 两个 provider，根据 task 参数自动选择。
    local 不可用时透明 fallback 到 cloud。

    用法:
        local = OllamaProvider(model="qwen3.5:4b")
        cloud = DeepSeekProvider(api_key="...", ...)
        router = LayeredRouter(local=local, cloud=cloud)
        result = router.generate(sys, usr, task="emotion_detection")
    """

    def __init__(self, local: BaseLLMProvider, cloud: BaseLLMProvider):
        self._local = local
        self._cloud = cloud
        self._local_available = True
        self._verify_local()

    def _verify_local(self):
        """快速验证本地模型是否可用。"""
        try:
            self._local.generate("test", "hello", task=None)
            self._local_available = True
            logger.info("本地模型可用: %s", getattr(self._local, "model", "unknown"))
        except Exception as e:
            self._local_available = False
            logger.warning("本地模型不可用，所有任务将使用云端: %s", e)

    def _pick(self, task: str | None) -> BaseLLMProvider:
        """根据任务选择 provider。"""
        if task is None:
            return self._cloud
        backend = _ROUTE_TABLE.get(task, "cloud")
        if backend == "local" and self._local_available:
            return self._local
        return self._cloud

    def _log_route(self, task: str | None, provider: BaseLLMProvider):
        backend = "local" if provider is self._local else "cloud"
        logger.debug("路由: task=%s → %s", task or "default", backend)

    # ── BaseLLMProvider 接口 ────────────────────────

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        task: str | None = None,
    ) -> str:
        p = self._pick(task)
        self._log_route(task, p)
        return p.generate(system_prompt, user_prompt, temperature)

    def generate_messages(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        task: str | None = None,
    ) -> str:
        p = self._pick(task)
        self._log_route(task, p)
        return p.generate_messages(messages, temperature)

    def generate_messages_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        task: str | None = None,
    ) -> Generator[str, None, None]:
        p = self._pick(task)
        self._log_route(task, p)
        return p.generate_messages_stream(messages, temperature)

    def get_embedding(self, text: str) -> list[float]:
        # Embedding 始终走云端（本地 embedding 质量差距大）
        return self._cloud.get_embedding(text)

    @property
    def local_available(self) -> bool:
        return self._local_available
