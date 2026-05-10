"""
知屿 (Zhiyu) Embedding 降级守护

监控 Embedding API 健康状态，在 API 故障时提供多级降级策略，
确保记忆检索系统在 Embedding 服务不可用时仍能正常运行。

降级级别：
  Normal  — API 正常，使用向量检索
  L1      — API 超时（>3s），使用会话内 embedding 缓存
  L2      — API 连续失败 3 次，回退到关键词检索（SQL LIKE）
  L3      — 关键词检索也失败，返回最近 N 条记忆（按时间倒序）
"""

import logging
import threading
import time
from enum import IntEnum
from typing import Any

logger = logging.getLogger(__name__)


class DegradationLevel(IntEnum):
    """Embedding 降级级别，数值越大降级越严重。"""
    NORMAL = 0
    L1_TIMEOUT_CACHE = 1
    L2_KEYWORD_SEARCH = 2
    L3_TIME_ORDER = 3


# 降级级别标签（供 UI 展示）
_LEVEL_LABELS = {
    DegradationLevel.NORMAL: "正常",
    DegradationLevel.L1_TIMEOUT_CACHE: "降级L1(缓存)",
    DegradationLevel.L2_KEYWORD_SEARCH: "降级L2(关键词)",
    DegradationLevel.L3_TIME_ORDER: "降级L3(时间序)",
}


class EmbeddingGuard:
    """Embedding API 健康守护器。

    包装 Embedding 调用，根据 API 健康状态自动选择检索策略。
    启动时检测一次，运行中每 5 分钟后台检测一次。

    Args:
        llm_client: LLM 客户端实例（提供 get_embedding 方法）。
        db_engine: SQLAlchemy 数据库引擎。
        user_id: 用户 ID。
        check_interval: 后台健康检查间隔（秒），默认 300（5分钟）。
    """

    # 连续失败多少次触发 L2 降级
    CONSECUTIVE_FAILURE_THRESHOLD = 3

    # API 超时阈值（秒），超过此值触发 L1 降级
    TIMEOUT_THRESHOLD = 3.0

    def __init__(
        self,
        llm_client: Any,
        db_engine: Any,
        user_id: str = "default",
        check_interval: float = 300.0,
    ) -> None:
        self._llm = llm_client
        self._db_engine = db_engine
        self._user_id = user_id
        self._check_interval = check_interval

        # 当前降级级别
        self._level = DegradationLevel.NORMAL

        # 连续失败计数
        self._consecutive_failures = 0

        # 会话内 embedding 缓存（query → embedding）
        self._embedding_cache: dict[str, list[float]] = {}

        # 降级期间待向量化记忆（memory_id 列表）
        self._pending_embeddings: list[str] = []

        # 降级期间写入的记忆（待 API 恢复后补充向量化）
        self._pending_writes: list[dict[str, Any]] = []

        # 后台健康检查线程控制
        self._check_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        # 上次健康检查时间
        self._last_check_time = 0.0

    # ── 公共属性 ──────────────────────────────────

    @property
    def degradation_level(self) -> DegradationLevel:
        """当前降级级别。"""
        return self._level

    @property
    def is_degraded(self) -> bool:
        """是否处于降级状态。"""
        return self._level != DegradationLevel.NORMAL

    @property
    def level_label(self) -> str:
        """当前降级级别的人类可读标签。"""
        return _LEVEL_LABELS.get(self._level, "未知")

    @property
    def pending_count(self) -> int:
        """待向量化的记忆数量。"""
        return len(self._pending_embeddings)

    # ── 核心方法 ──────────────────────────────────

    def get_embedding(self, text: str) -> list[float] | None:
        """获取 embedding，根据降级级别选择策略。

        Args:
            text: 待向量化的文本。

        Returns:
            向量列表；降级时返回 None（调用方应使用替代检索策略）。
        """
        # L3: 完全降级，不尝试调用
        if self._level >= DegradationLevel.L3_TIME_ORDER:
            logger.debug("Embedding 完全降级 (L3)，跳过向量化")
            return None

        # 检查会话内缓存
        if text in self._embedding_cache:
            return self._embedding_cache[text]

        # L2: 仅允许使用缓存，不调用 API
        if self._level >= DegradationLevel.L2_KEYWORD_SEARCH:
            logger.debug("Embedding 降级 (L2)，仅使用缓存")
            return None

        # 尝试调用 API
        start_time = time.time()
        try:
            embedding = self._llm.get_embedding(text)
            elapsed = time.time() - start_time

            # 成功：重置失败计数
            self._consecutive_failures = 0

            # 检查是否超时 → 触发 L1
            if elapsed > self.TIMEOUT_THRESHOLD:
                logger.warning(
                    "Embedding API 响应缓慢 (%.1fs > %.1fs)，触发 L1 降级",
                    elapsed, self.TIMEOUT_THRESHOLD,
                )
                self._level = DegradationLevel.L1_TIMEOUT_CACHE

            # 缓存结果
            self._embedding_cache[text] = embedding
            if len(self._embedding_cache) > 100:
                oldest_key = next(iter(self._embedding_cache))
                del self._embedding_cache[oldest_key]

            return embedding

        except Exception as e:
            elapsed = time.time() - start_time
            self._consecutive_failures += 1
            logger.warning(
                "Embedding API 调用失败 (第 %d 次, 耗时 %.1fs): %s",
                self._consecutive_failures, elapsed, e,
            )

            # 检查是否应升级降级
            if self._consecutive_failures >= self.CONSECUTIVE_FAILURE_THRESHOLD:
                if self._level < DegradationLevel.L2_KEYWORD_SEARCH:
                    logger.error(
                        "Embedding API 连续失败 %d 次，升级至 L2 降级（关键词检索）",
                        self._consecutive_failures,
                    )
                    self._level = DegradationLevel.L2_KEYWORD_SEARCH

            return None

    def _query_all_records(self) -> list[Any]:
        """从数据库查询当前用户的所有记忆记录。

        提取为独立方法以便测试时 mock，避免依赖 sqlmodel。

        Returns:
            MemoryRecord 对象列表。
        """
        from sqlmodel import select
        from memory.models import MemoryRecord, Session

        with Session(self._db_engine) as session:
            statement = select(MemoryRecord).where(
                MemoryRecord.user_id == self._user_id,
            )
            return list(session.exec(statement).all())

    def retrieve_fallback(
        self,
        query: str,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """降级检索：关键词匹配 + 时间倒序回退。

        当 Embedding API 不可用时，使用 SQL LIKE 做关键词匹配。
        如果关键词匹配也失败（L3），返回最近 N 条记忆。

        Args:
            query: 查询文本。
            limit: 返回数量上限。

        Returns:
            记忆列表，格式与 LongTermMemory.retrieve() 返回一致。
        """
        try:
            records = self._query_all_records()

            # L2: 尝试关键词匹配
            if self._level <= DegradationLevel.L2_KEYWORD_SEARCH:
                import json

                query_lower = query.lower()
                results: list[dict[str, Any]] = []

                for r in records:
                    # content 包含匹配
                    if query_lower in r.content.lower():
                        score = 0.3  # 基础分
                        # keywords 字段匹配加分
                        if r.keywords:
                            try:
                                keywords = json.loads(r.keywords)
                                if isinstance(keywords, list) and any(
                                    kw.lower() in query_lower for kw in keywords
                                ):
                                    score = 0.5
                            except (json.JSONDecodeError, TypeError):
                                pass
                        results.append({
                            "id": r.id,
                            "content": r.content,
                            "category": r.category,
                            "importance": r.importance,
                            "score": score,
                            "access_count": r.access_count,
                            "source": "keyword",
                        })

                if results:
                    # 按分数降序
                    results.sort(key=lambda x: x["score"], reverse=True)
                    logger.info(
                        "L2 关键词检索命中 %d 条记忆",
                        len(results),
                    )
                    return results[:limit]

                # 关键词匹配无结果，升级到 L3
                if self._level < DegradationLevel.L3_TIME_ORDER:
                    logger.warning("关键词检索无结果，升级至 L3 降级（时间倒序）")
                    self._level = DegradationLevel.L3_TIME_ORDER

            # L3: 按时间倒序返回最近 N 条
            sorted_records = sorted(
                records,
                key=lambda r: (r.created_at, r.importance),
                reverse=True,
            )
            results = []
            for r in sorted_records[:limit]:
                results.append({
                    "id": r.id,
                    "content": r.content,
                    "category": r.category,
                    "importance": r.importance,
                    "score": r.importance * 0.3,  # 低基础分
                    "access_count": r.access_count,
                    "source": "time_order",
                })
            logger.info(
                "L3 时间倒序返回 %d 条记忆",
                len(results),
            )
            return results

        except Exception as e:
            logger.error("降级检索失败: %s", e)
            return []

    def record_pending_embedding(self, memory_id: str) -> None:
        """记录降级期间写入的记忆 ID（待后续补充向量化）。

        Args:
            memory_id: 记忆 ID。
        """
        if self.is_degraded and memory_id not in self._pending_embeddings:
            self._pending_embeddings.append(memory_id)
            logger.info("记录待向量化记忆 %s（共 %d 条）", memory_id[:8], len(self._pending_embeddings))

    def get_pending_embeddings(self) -> list[str]:
        """获取待向量化的记忆 ID 列表并清空。"""
        pending = self._pending_embeddings[:]
        self._pending_embeddings.clear()
        return pending

    # ── 健康检查 ──────────────────────────────────

    def health_check(self) -> bool:
        """执行一次健康检查。

        尝试调用 Embedding API，成功则恢复正常级别。

        Returns:
            API 是否可用。
        """
        try:
            start_time = time.time()
            self._llm.get_embedding("health check")
            elapsed = time.time() - start_time

            # API 可用，恢复正常
            if self._level != DegradationLevel.NORMAL:
                logger.info(
                    "Embedding API 恢复正常 (耗时 %.1fs)，降级级别 %s → Normal",
                    elapsed, self._level_label,
                )
            self._level = DegradationLevel.NORMAL
            self._consecutive_failures = 0
            self._last_check_time = time.time()
            return True

        except Exception as e:
            logger.debug("Embedding 健康检查失败: %s", e)
            self._last_check_time = time.time()
            return False

    def start_background_check(self) -> None:
        """启动后台健康检查线程。"""
        if self._check_thread is not None and self._check_thread.is_alive():
            return

        self._stop_event.clear()

        def _check_loop() -> None:
            while not self._stop_event.is_set():
                self._stop_event.wait(self._check_interval)
                if self._stop_event.is_set():
                    break
                # 仅在降级状态下检查
                if self.is_degraded:
                    self.health_check()
                else:
                    self._last_check_time = time.time()

        self._check_thread = threading.Thread(
            target=_check_loop,
            name="embedding-guard-check",
            daemon=True,
        )
        self._check_thread.start()
        logger.info("Embedding 后台健康检查已启动（间隔 %.0f 秒）", self._check_interval)

    def stop_background_check(self) -> None:
        """停止后台健康检查线程。"""
        self._stop_event.set()
        if self._check_thread is not None:
            self._check_thread.join(timeout=5.0)
            self._check_thread = None
        logger.info("Embedding 后台健康检查已停止")
