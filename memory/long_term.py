"""
知屿 (Zhiyu) 长期记忆模块

双层持久化存储：ChromaDB（向量检索）+ SQLite（结构化备份）。
提供异步写入、评分公式检索、和记忆强化机制。
"""

import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TYPE_CHECKING

import chromadb
from sqlmodel import select

from config import settings
from core.llm_client import LLMClient
from core.prompts import estimate_tokens
from memory.models import MemoryRecord, MemoryCorrection, get_engine, Session

if TYPE_CHECKING:
    from memory.graph import MemoryGraph
    from memory.embedding_guard import EmbeddingGuard

logger = logging.getLogger(__name__)


class LongTermMemory:
    """长期记忆管理器。

    负责记忆的持久化存储、向量检索、评分排序和强化更新。
    所有写入操作通过 ThreadPoolExecutor 异步执行，不阻塞主对话。

    Args:
        llm_client: LLM 客户端实例（用于向量化）。
    """

    COLLECTION_NAME = "zhiyu_memories"

    def __init__(self, llm_client: LLMClient, user_id: str = "default") -> None:
        self._llm = llm_client
        self._user_id = user_id
        from config import get_runtime_db_path

        self._db_engine = get_engine(get_runtime_db_path())

        # 初始化 ChromaDB 持久化客户端
        self._chroma_client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=chromadb.Settings(anonymized_telemetry=False),
        )
        # 每个用户独立的 Collection
        collection_name = f"{self.COLLECTION_NAME}_{user_id}"
        self._collection = self._migrate_or_create_collection(collection_name)

        # 异步写入线程池（单线程，确保顺序性）
        self._executor = ThreadPoolExecutor(max_workers=1)

        # Embedding 降级守护（Phase 9，由 engine.py 注入）
        self._embedding_guard: "EmbeddingGuard | None" = None

    def _migrate_or_create_collection(self, collection_name: str):
        """迁移旧集合数据到新的用户隔离集合。

        Phase 6 之前所有数据存储在 'zhiyu_memories' 中，
        Phase 6 改为 'zhiyu_memories_{user_id}'。
        如果目标集合为空且旧集合存在且有数据，则自动迁移。
        """
        target = self._chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # 目标集合已有数据，无需迁移；如果 count 异常，直接保留现有集合句柄并延后降级。
        try:
            if target.count() > 0:
                return target
        except Exception as exc:
            logger.warning(
                "ChromaDB 集合 %s 统计失败，跳过迁移并继续使用当前句柄: %s",
                collection_name,
                exc,
            )
            return target

        # 尝试从旧集合迁移（仅 default 用户）
        if self._user_id == "default":
            try:
                old_collection = self._chroma_client.get_collection(
                    name=self.COLLECTION_NAME
                )
                try:
                    old_count = old_collection.count()
                except Exception as exc:
                    logger.warning(
                        "ChromaDB 旧集合 %s 统计失败，跳过迁移: %s",
                        self.COLLECTION_NAME,
                        exc,
                    )
                    return target
                if old_count > 0:
                    # 一次性读取后再分批写入，避免重复迁移同一批数据
                    batch = old_collection.get(
                        include=["documents", "embeddings", "metadatas"]
                    )
                    ids = batch.get("ids", [])
                    docs = batch.get("documents", [])
                    embs = batch.get("embeddings", [])
                    metas = batch.get("metadatas", [])

                    batch_size = 100
                    for offset in range(0, len(ids), batch_size):
                        end = offset + batch_size
                        target.add(
                            ids=ids[offset:end],
                            documents=docs[offset:end],
                            embeddings=embs[offset:end],
                            metadatas=metas[offset:end],
                        )
                    logger.info(
                        "ChromaDB 迁移完成: %s → %s (%d 条)",
                        self.COLLECTION_NAME, collection_name, old_count,
                    )
            except Exception:
                # 旧集合不存在，正常情况
                pass

        return target

    def set_embedding_guard(self, guard: "EmbeddingGuard") -> None:
        """注入 Embedding 降级守护器。

        Args:
            guard: EmbeddingGuard 实例。
        """
        self._embedding_guard = guard

    def submit_async(self, fn, *args, **kwargs) -> None:
        """提交异步任务到内部线程池。

        Args:
            fn: 要异步执行的函数。
            *args, **kwargs: 传递给 fn 的参数。
        """
        future = self._executor.submit(fn, *args, **kwargs)

        def _log_future_error(done_future) -> None:
            try:
                done_future.result()
            except Exception as e:
                logger.error("异步任务执行失败: %s", e, exc_info=True)

        future.add_done_callback(_log_future_error)

    # ──────────────────────────────────────────
    #  检索与评分
    # ──────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        token_budget: int | None = None,
        graph: "MemoryGraph | None" = None,
        current_topic: str | None = None,
    ) -> list[dict[str, Any]]:
        """检索与 query 相关的长期记忆，按评分公式排序。

        流程：
        1. 对 query 做 embedding（带缓存）
        2. 关键词预匹配获取候选 ID 集合
        3. 从 ChromaDB 检索 Top-K
        4. 使用评分公式精排（含话题加成和关键词加成）
        5. 图谱关联记忆补充与融合排序
        6. 按 Token 预算截取

        Args:
            query: 查询文本（通常是用户当前输入）。
            token_budget: 最大 Token 预算，默认使用配置值。
            graph: 记忆图谱实例（可选），用于关联记忆补充。
            current_topic: 当前对话话题（可选），用于话题加成。

        Returns:
            记忆列表，每项包含 content、score、id、category，
            可选 graph_linked（图谱关联来源 ID），
            按分数从高到低排列。
        """
        if self._collection.count() == 0:
            return []

        if token_budget is None:
            token_budget = settings.long_term_token_budget

        # ── Embedding 降级路径（Phase 9）──
        if self._embedding_guard and self._embedding_guard.is_degraded:
            logger.info("Embedding 处于降级模式 (%s)，使用降级检索", self._embedding_guard.level_label)
            fallback_results = self._embedding_guard.retrieve_fallback(
                query, limit=settings.chroma_top_k,
            )
            # 按 token 预算截取
            selected: list[dict[str, Any]] = []
            used_tokens = 0
            for mem in fallback_results:
                est_tokens = estimate_tokens(mem["content"])
                if used_tokens + est_tokens > token_budget:
                    break
                selected.append(mem)
                used_tokens += est_tokens
            return selected

        # ── 正常检索路径 ──

        # 向量化查询（通过 EmbeddingGuard 包装）
        if self._embedding_guard:
            query_embedding = self._embedding_guard.get_embedding(query)
            if query_embedding is None:
                # Guard 返回 None（API 失败），走降级
                logger.warning("Embedding 获取失败，走降级检索")
                fallback_results = self._embedding_guard.retrieve_fallback(
                    query, limit=settings.chroma_top_k,
                )
                selected_fb: list[dict[str, Any]] = []
                used_fb = 0
                for mem in fallback_results:
                    est_fb = estimate_tokens(mem["content"])
                    if used_fb + est_fb > token_budget:
                        break
                    selected_fb.append(mem)
                    used_fb += est_fb
                return selected_fb
        else:
            query_embedding = self._get_embedding_cached(query)

        # ChromaDB 检索
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(settings.chroma_top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        if not results["ids"] or not results["ids"][0]:
            return []

        now_ts = int(time.time())
        scored_memories: list[dict[str, Any]] = []
        existing_ids: set[str] = set()

        for i, doc_id in enumerate(results["ids"][0]):
            content = results["documents"][0][i]
            metadata = results["metadatas"][0][i]
            distance = results["distances"][0][i]

            # cosine distance → similarity
            similarity = 1.0 - distance

            # 计算时间衰减因子
            last_access = metadata.get("last_access", now_ts)
            delta_days = max(0, (now_ts - last_access) / 86400.0)
            time_factor = math.exp(-0.05 * delta_days)

            # 访问频率因子
            access_count = metadata.get("access_count", 0)
            access_factor = 0.1 * min(access_count, 10)

            # 评分公式（v2: 加入 importance 权重）
            importance = metadata.get("importance", 0.5)
            score = similarity * (importance * 0.4 + 0.4 + time_factor + access_factor)

            # 话题加成（Phase 8.3）
            if current_topic:
                category = metadata.get("category", "fact")
                if self._topic_matches(current_topic, category):
                    score += 0.2

            # 关键词加成（Phase 8.4）
            keywords = metadata.get("keywords", "")
            if keywords:
                score += self._keyword_boost(query, keywords)

            scored_memories.append({
                "id": doc_id,
                "content": content,
                "category": metadata.get("category", "fact"),
                "importance": metadata.get("importance", 0.5),
                "score": score,
                "access_count": access_count,
            })
            existing_ids.add(doc_id)

        # ── 图谱融合检索（Phase 8.1）──
        if graph:
            graph_memories = self._fetch_graph_linked(
                graph, scored_memories, existing_ids, now_ts,
            )
            scored_memories.extend(graph_memories)

        # 按分数从高到低排序
        scored_memories.sort(key=lambda x: x["score"], reverse=True)

        # 按 Token 预算截取（图谱触发记忆不超过预算的 20%）
        selected: list[dict[str, Any]] = []
        used_tokens = 0
        graph_budget = int(token_budget * 0.2)
        graph_tokens_used = 0

        for mem in scored_memories:
            est_tokens = estimate_tokens(mem["content"])
            is_graph_linked = bool(mem.get("graph_linked"))

            if is_graph_linked:
                if graph_tokens_used + est_tokens > graph_budget:
                    continue
                if used_tokens + est_tokens > token_budget:
                    continue
                graph_tokens_used += est_tokens
            else:
                if used_tokens + est_tokens > token_budget:
                    break

            selected.append(mem)
            used_tokens += est_tokens

        logger.debug(
            "检索到 %d 条记忆，按预算截取 %d 条（预算 %d tokens，图谱 %d tokens）",
            len(scored_memories),
            len(selected),
            token_budget,
            graph_tokens_used,
        )

        return selected

    # ── Embedding 查询缓存 ──────────────────────

    def _get_embedding_cached(self, text: str) -> list[float]:
        """获取 embedding，同一 query 在会话内不重复调用 API。

        Args:
            text: 待向量化的文本。

        Returns:
            向量列表。
        """
        cache = getattr(self, "_embedding_cache", None)
        if cache is None:
            cache = {}
            self._embedding_cache = cache

        if text in cache:
            return cache[text]

        embedding = self._llm.get_embedding(text)
        cache[text] = embedding
        # 限制缓存大小，防止内存泄漏
        if len(cache) > 50:
            oldest_key = next(iter(cache))
            del cache[oldest_key]
        return embedding

    # ── 图谱关联补充 ──────────────────────────────

    def _fetch_graph_linked(
        self,
        graph: "MemoryGraph",
        scored_memories: list[dict[str, Any]],
        existing_ids: set[str],
        now_ts: int,
    ) -> list[dict[str, Any]]:
        """从图谱中获取关联记忆并计算加成分数。

        对 Top-K 中每条记忆获取其关联记忆，计算图谱加成后合并。

        Args:
            graph: 记忆图谱实例。
            scored_memories: 已评分的检索结果。
            existing_ids: 已存在的记忆 ID 集合（避免重复）。
            now_ts: 当前时间戳。

        Returns:
            图谱关联的记忆列表（已评分）。
        """
        # 只对 score 最高的前 5 条做图谱扩展（性能权衡）
        top_memories = scored_memories[:5]
        graph_additions: list[dict[str, Any]] = []

        for mem in top_memories:
            try:
                linked = graph.get_linked_memories(mem["id"], direction="both")
                for link in linked:
                    linked_id = link.get("linked_id", "")
                    if not linked_id or linked_id in existing_ids:
                        continue

                    # 直接关联：base_score * 0.7 + 0.15
                    linked_score = mem["score"] * 0.7 + 0.15
                    content = link.get("content", "")
                    if not content:
                        continue

                    # 从 SQLite 获取完整 metadata
                    try:
                        with Session(self._db_engine) as session:
                            record = session.get(MemoryRecord, linked_id)
                            if record and record.user_id == self._user_id:
                                category = record.category
                                importance = record.importance
                                access_count = record.access_count
                                last_access = record.last_access
                            else:
                                continue
                    except Exception:
                        category = "fact"
                        importance = 0.5
                        access_count = 0
                        last_access = now_ts

                    delta_days = max(0, (now_ts - last_access) / 86400.0)
                    time_factor = math.exp(-0.05 * delta_days)
                    access_factor = 0.1 * min(access_count, 10)
                    base_score = importance * (0.7 + time_factor + access_factor)

                    # 取图谱加成分数和自身基础分数的较大值
                    final_score = max(linked_score, base_score * 0.6)

                    graph_additions.append({
                        "id": linked_id,
                        "content": content,
                        "category": category,
                        "importance": importance,
                        "score": final_score,
                        "access_count": access_count,
                        "graph_linked": mem["id"],  # 标注关联来源
                    })
                    existing_ids.add(linked_id)

            except Exception as e:
                logger.debug("图谱关联获取失败 (%s): %s", mem["id"][:8], e)

        return graph_additions

    # ── 话题匹配 ──────────────────────────────────

    @staticmethod
    def _topic_matches(topic: str, category: str) -> bool:
        """判断对话话题是否与记忆分类匹配。

        Args:
            topic: 当前话题标识。
            category: 记忆分类。

        Returns:
            是否匹配。
        """
        mapping = {
            "daily": {"fact", "preference", "event"},
            "emotional": {"opinion", "relationship", "fact"},
            "work_study": {"fact", "opinion", "skill"},
            "hobby": {"preference", "fact", "event"},
            "health": {"fact", "event", "preference"},
            "life_plan": {"opinion", "fact", "event"},
        }
        return category in mapping.get(topic, set())

    # ── 关键词匹配 ────────────────────────────────

    @staticmethod
    def _keyword_boost(query: str, keywords_json: str) -> float:
        """计算查询与记忆关键词的匹配加成。

        Args:
            query: 查询文本。
            keywords_json: JSON 数组字符串，如 '["加班","项目A"]'。

        Returns:
            加成分数（0.0 ~ 0.2）。
        """
        try:
            import json
            keywords = json.loads(keywords_json)
            if not isinstance(keywords, list):
                return 0.0
        except (json.JSONDecodeError, TypeError):
            return 0.0

        query_lower = query.lower()
        hit_count = sum(1 for kw in keywords if kw.lower() in query_lower)
        if hit_count == 0:
            return 0.0

        # 命中越多加成越高，上限 0.2
        return min(0.2, hit_count * 0.1)

    # ── 关键词预匹配 ──────────────────────────────

    def keyword_search(self, query: str, limit: int = 5) -> list[str]:
        """通过关键词从 SQLite 中模糊匹配记忆。

        使用 SQL LIKE 做数据库层面的过滤，避免全表加载到内存。

        Args:
            query: 查询文本。
            limit: 返回数量上限。

        Returns:
            匹配的记忆内容列表。
        """
        try:
            query_lower = query.lower()
            # 取前 20 个字符作为 LIKE 模式（避免过长的模式）
            like_pattern = f"%{query_lower[:20]}%"

            with Session(self._db_engine) as session:
                # 先按 content LIKE 筛选
                statement = select(MemoryRecord).where(
                    MemoryRecord.user_id == self._user_id,
                    MemoryRecord.content.ilike(like_pattern),
                ).limit(limit * 2)  # 多取一些，后续关键词二次筛选
                records = session.exec(statement).all()

            results = []
            seen_contents: set[str] = set()
            for r in records:
                if r.content.lower() in seen_contents:
                    continue
                results.append(r.content)
                seen_contents.add(r.content.lower())
                if len(results) >= limit:
                    break

            # 如果 content LIKE 结果不够，尝试 keywords 字段
            if len(results) < limit:
                try:
                    import json
                    with Session(self._db_engine) as session:
                        all_statement = select(MemoryRecord).where(
                            MemoryRecord.user_id == self._user_id,
                        )
                        all_records = session.exec(all_statement).all()
                    for r in all_records:
                        if r.content in results:
                            continue
                        if r.keywords:
                            try:
                                keywords = json.loads(r.keywords)
                                if isinstance(keywords, list) and any(
                                    kw.lower() in query_lower for kw in keywords
                                ):
                                    results.append(r.content)
                                    if len(results) >= limit:
                                        break
                            except (json.JSONDecodeError, TypeError):
                                pass
                except Exception:
                    pass

            return results[:limit]

        except Exception as e:
            logger.debug("关键词搜索失败: %s", e)
            return []

    # ──────────────────────────────────────────
    #  记忆命中跟踪（供后续强化使用）
    # ──────────────────────────────────────────

    def track_access(self, memory_ids: list[str]) -> None:
        """异步更新被检索命中的记忆（access_count +1, last_access 刷新）。

        Args:
            memory_ids: 被命中的记忆 ID 列表。
        """
        if not memory_ids:
            return

        def _do_update() -> None:
            now_ts = int(time.time())
            for mem_id in memory_ids:
                try:
                    # 更新 ChromaDB
                    existing = self._collection.get(ids=[mem_id], include=["metadatas"])
                    if existing["metadatas"]:
                        meta = existing["metadatas"][0].copy()
                        meta["access_count"] = meta.get("access_count", 0) + 1
                        meta["last_access"] = now_ts
                        self._collection.update(
                            ids=[mem_id],
                            metadatas=[meta],
                        )

                    # 更新 SQLite
                    with Session(self._db_engine) as session:
                        record = session.get(MemoryRecord, mem_id)
                        if record and record.user_id == self._user_id:
                            record.access_count += 1
                            record.last_access = now_ts
                            session.add(record)
                            session.commit()
                except Exception as e:
                    logger.error("强化记忆 %s 失败: %s", mem_id, e)

        self.submit_async(_do_update)

    # ──────────────────────────────────────────
    #  写入
    # ──────────────────────────────────────────

    def write(self, facts: list[dict[str, Any]]) -> list[str]:
        """同步写入新的记忆（通过去重后的 fact 列表）。

        同时写入 ChromaDB 和 SQLite，初始化 access_count=0。

        Args:
            facts: 事实列表，每项包含 content、importance、category 和 id。

        Returns:
            成功写入的记忆 ID 列表。
        """
        written_ids: list[str] = []
        now_ts = int(time.time())

        for fact in facts:
            content = fact["content"]
            importance = fact["importance"]
            category = fact.get("category", "fact")
            mem_id = fact.get("id", "")
            raw_keywords = fact.get("keywords", [])

            # 兼容调用方传入 str/list/None，统一成字符串列表。
            if isinstance(raw_keywords, list):
                keywords = [str(kw).strip() for kw in raw_keywords if str(kw).strip()]
            elif isinstance(raw_keywords, str):
                kw = raw_keywords.strip()
                keywords = [kw] if kw else []
            else:
                keywords = []

            created_at = int(fact.get("created_at", now_ts))
            last_access = int(fact.get("last_access", created_at))
            access_count = int(fact.get("access_count", 0))

            if not mem_id:
                logger.warning("跳过无 ID 的 fact: %s", content)
                continue

            try:
                # 获取 embedding（Phase 9: 走 EmbeddingGuard）
                if self._embedding_guard:
                    embedding = self._embedding_guard.get_embedding(content)
                    if embedding is None:
                        # 降级期间：写入 SQLite，记录 pending，跳过 ChromaDB
                        logger.warning("Embedding 降级，记忆 %s 仅写入 SQLite（待补充向量化）", mem_id[:8])
                        import json as _json
                        keywords_str = _json.dumps(keywords, ensure_ascii=False) if keywords else ""

                        record = MemoryRecord(
                            id=mem_id,
                            user_id=self._user_id,
                            content=content,
                            category=category,
                            importance=importance,
                            created_at=created_at,
                            last_access=last_access,
                            access_count=access_count,
                            keywords=keywords_str,
                        )
                        with Session(self._db_engine) as session:
                            session.add(record)
                            session.commit()

                        self._embedding_guard.record_pending_embedding(mem_id)
                        written_ids.append(mem_id)
                        continue
                else:
                    embedding = self._llm.get_embedding(content)

                # 序列化关键词为 JSON 字符串
                import json as _json
                keywords_str = _json.dumps(keywords, ensure_ascii=False) if keywords else ""

                # 写入 ChromaDB
                metadata = {
                    "importance": importance,
                    "category": category,
                    "created_at": created_at,
                    "last_access": last_access,
                    "access_count": access_count,
                    "keywords": keywords_str,
                }
                self._collection.add(
                    ids=[mem_id],
                    documents=[content],
                    embeddings=[embedding],
                    metadatas=[metadata],
                )

                # 写入 SQLite
                record = MemoryRecord(
                    id=mem_id,
                    user_id=self._user_id,
                    content=content,
                    category=category,
                    importance=importance,
                    created_at=created_at,
                    last_access=last_access,
                    access_count=access_count,
                    keywords=keywords_str,
                )
                with Session(self._db_engine) as session:
                    session.add(record)
                    session.commit()

                written_ids.append(mem_id)
                logger.info("写入记忆 [%s]: %s (重要性: %.1f)", mem_id[:8], content[:50], importance)

            except Exception as e:
                logger.error("写入记忆失败: %s - %s", content, e)

        return written_ids

    def write_async(self, facts: list[dict[str, Any]]) -> None:
        """异步提交写入任务（不阻塞主线程）。

        Args:
            facts: 事实列表，每项包含 content、importance 和 id。
        """
        if not facts:
            return
        self.submit_async(self.write, facts)

    # ──────────────────────────────────────────
    #  去重检查
    # ──────────────────────────────────────────

    def check_similarity(
        self,
        text: str,
        embedding: list[float],
        threshold: float | None = None,
    ) -> dict[str, Any] | None:
        """检查文本是否与已有记忆高度相似（去重）。

        Args:
            text: 待检查的文本。
            embedding: 文本的向量表示。
            threshold: 相似度阈值，默认使用配置值。

        Returns:
            如果存在相似度超过阈值的已有记忆，返回其信息；
            否则返回 None。
        """
        if self._collection.count() == 0:
            return None

        if threshold is None:
            threshold = settings.chroma_similarity_threshold

        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=1,
            include=["documents", "metadatas", "distances"],
        )

        if not results["ids"] or not results["ids"][0]:
            return None

        distance = results["distances"][0][0]
        similarity = 1.0 - distance

        if similarity > threshold:
            return {
                "id": results["ids"][0][0],
                "content": results["documents"][0][0],
                "metadata": results["metadatas"][0][0],
                "similarity": similarity,
            }

        return None

    def strengthen(self, memory_id: str) -> None:
        """强化单条记忆（access_count +1, last_access 刷新）。

        Args:
            memory_id: 要强化的记忆 ID。
        """
        self.track_access([memory_id])

    def update_content(self, memory_id: str, new_content: str) -> None:
        """更新记忆内容（用于冲突记忆解决）。

        同时更新 SQLite 和 ChromaDB 中的内容，并重新向量化。

        Args:
            memory_id: 记忆 ID。
            new_content: 新的记忆内容。
        """
        now_ts = int(time.time())

        try:
            # 获取新 embedding
            new_embedding = self._llm.get_embedding(new_content)

            # 更新 ChromaDB
            existing = self._collection.get(ids=[memory_id], include=["metadatas"])
            if existing["metadatas"]:
                meta = existing["metadatas"][0].copy()
                meta["last_access"] = now_ts
                meta["access_count"] = meta.get("access_count", 0) + 1
                self._collection.update(
                    ids=[memory_id],
                    documents=[new_content],
                    embeddings=[new_embedding],
                    metadatas=[meta],
                )

            # 更新 SQLite
            with Session(self._db_engine) as session:
                record = session.get(MemoryRecord, memory_id)
                if record and record.user_id == self._user_id:
                    record.content = new_content
                    record.last_access = now_ts
                    record.access_count += 1
                    session.add(record)
                    session.commit()

            logger.info("记忆内容已更新 %s: %s", memory_id[:8], new_content[:50])

        except Exception as e:
            logger.error("更新记忆内容失败 %s: %s", memory_id, e)

    # ──────────────────────────────────────────
    #  遗忘机制
    # ──────────────────────────────────────────

    def forget_decay(self) -> int:
        """执行记忆衰减：降低过期记忆的重要性，淘汰低于阈值的记忆。

        衰减规则（同时满足以下条件才衰减）：
        1. 超过 30 天未被访问
        2. 访问次数 ≤ 1
        3. 原始重要性 < 0.7

        淘汰规则（满足以下任一则删除）：
        1. 重要性衰减至 < 0.2
        2. 超过 90 天未被访问 且 访问次数 == 0

        Returns:
            被淘汰的记忆数量。
        """
        now_ts = int(time.time())
        thirty_days = 30 * 86400
        decayed = 0
        removed = 0
        to_remove_ids: list[str] = []
        to_update: list[MemoryRecord] = []

        try:
            with Session(self._db_engine) as session:
                # 使用 SQL WHERE 条件在数据库层面过滤淘汰候选
                # 淘汰条件：importance < 0.2 或 (90天+未访问 且 访问次数==0)
                ninety_days = 90 * 86400
                remove_cond = (
                    (MemoryRecord.importance < 0.2)
                    | (
                        ((now_ts - MemoryRecord.last_access) > ninety_days)
                        & (MemoryRecord.access_count == 0)
                    )
                )
                remove_statement = select(MemoryRecord).where(
                    MemoryRecord.user_id == self._user_id,
                    remove_cond,
                )
                remove_candidates = session.exec(remove_statement).all()
                for record in remove_candidates:
                    to_remove_ids.append(record.id)

                # 衰减候选：30天+未访问，访问≤1，重要性<0.7，且未低于淘汰线
                decay_statement = select(MemoryRecord).where(
                    MemoryRecord.user_id == self._user_id,
                    (now_ts - MemoryRecord.last_access) > thirty_days,
                    MemoryRecord.access_count <= 1,
                    MemoryRecord.importance < 0.7,
                    MemoryRecord.importance >= 0.2,
                )
                decay_candidates = session.exec(decay_statement).all()
                for record in decay_candidates:
                    record.importance = max(0.1, record.importance - 0.1)
                    to_update.append(record)
                    decayed += 1

                # 批量更新衰减
                for record in to_update:
                    session.add(record)
                    # 同步更新 ChromaDB
                    try:
                        existing = self._collection.get(
                            ids=[record.id], include=["metadatas"],
                        )
                        if existing["metadatas"]:
                            meta = existing["metadatas"][0].copy()
                            meta["importance"] = record.importance
                            self._collection.update(
                                ids=[record.id], metadatas=[meta],
                            )
                    except Exception as e:
                        logger.warning("同步衰减到 ChromaDB 失败 %s: %s", record.id, e)

                # 批量删除淘汰
                for mem_id in to_remove_ids:
                    record = session.get(MemoryRecord, mem_id)
                    if record:
                        session.delete(record)
                    try:
                        self._collection.delete(ids=[mem_id])
                    except Exception as e:
                        logger.warning("从 ChromaDB 删除失败 %s: %s", mem_id, e)
                    removed += 1

                session.commit()

        except Exception as e:
            logger.error("遗忘机制执行失败: %s", e)

        if decayed > 0 or removed > 0:
            logger.info("遗忘机制: 衰减 %d 条，淘汰 %d 条", decayed, removed)

        return removed

    # ──────────────────────────────────────────
    #  记忆管理（供 /memory 命令使用）
    # ──────────────────────────────────────────

    def list_all(self, category: str | None = None) -> list[dict[str, Any]]:
        """列出所有记忆（支持按分类过滤）。

        Args:
            category: 可选的分类过滤（如 "identity"、"preference"）。

        Returns:
            记忆列表，每项包含 id、content、category、importance、
            created_at、last_access、access_count、days_since_access。
            按重要性降序排列。
        """
        with Session(self._db_engine) as session:
            statement = select(MemoryRecord).where(
                MemoryRecord.user_id == self._user_id
            )
            records = session.exec(statement).all()

        results: list[dict[str, Any]] = []
        now_ts = int(time.time())
        for r in records:
            if category and r.category != category:
                continue
            results.append({
                "id": r.id,
                "content": r.content,
                "category": r.category,
                "importance": r.importance,
                "created_at": r.created_at,
                "last_access": r.last_access,
                "access_count": r.access_count,
                "days_since_access": (now_ts - r.last_access) / 86400.0,
            })

        # 按重要性降序排列
        results.sort(key=lambda x: x["importance"], reverse=True)
        return results

    def delete_by_id(self, memory_id: str) -> bool:
        """删除指定 ID 的记忆（同时从 SQLite 和 ChromaDB 删除）。

        同时级联清理记忆图谱中与该记忆相关的所有关联边。

        Args:
            memory_id: 记忆 ID。

        Returns:
            是否成功删除。
        """
        try:
            # 从 SQLite 删除
            with Session(self._db_engine) as session:
                record = session.get(MemoryRecord, memory_id)
                if not record or record.user_id != self._user_id:
                    return False
                session.delete(record)
                session.commit()

            # 从 ChromaDB 删除
            self._collection.delete(ids=[memory_id])

            # 级联清理图谱关联边（防止孤立链接）
            try:
                from memory.graph import MemoryGraph
                graph = MemoryGraph(user_id=self._user_id)
                deleted_links = graph.delete_links_for_memory(memory_id)
                if deleted_links > 0:
                    logger.info("已清理记忆 %s 的 %d 条图谱关联", memory_id[:8], deleted_links)
            except Exception as e:
                logger.warning("清理图谱关联失败 %s: %s", memory_id[:8], e)

            logger.info("已删除记忆 %s", memory_id)
            return True
        except Exception as e:
            logger.error("删除记忆 %s 失败: %s", memory_id, e)
            return False

    def add_correction_log(
        self,
        memory_id: str,
        old_content: str,
        new_content: str,
        source: str = "conversation",
    ) -> None:
        """记录记忆纠错日志。

        Args:
            memory_id: 被纠正的记忆 ID。
            old_content: 原始内容。
            new_content: 新内容。
            source: 纠正来源。
        """
        now_ts = int(time.time())
        try:
            record = MemoryCorrection(
                memory_id=memory_id,
                old_content=old_content,
                new_content=new_content,
                source=source,
                corrected_at=now_ts,
                user_id=self._user_id,
            )
            with Session(self._db_engine) as session:
                session.add(record)
                session.commit()
            logger.info("纠错日志已记录: %s", memory_id[:8])
        except Exception as e:
            logger.error("记录纠错日志失败: %s", e)

    def list_corrections(self, limit: int = 20) -> list[dict[str, Any]]:
        """列出纠错记录。

        Args:
            limit: 返回数量上限。

        Returns:
            纠错记录列表。
        """
        try:
            with Session(self._db_engine) as session:
                statement = select(MemoryCorrection).where(
                    MemoryCorrection.user_id == self._user_id,
                ).order_by(MemoryCorrection.corrected_at.desc())
                records = session.exec(statement).all()

            results = []
            for r in records[:limit]:
                results.append({
                    "id": r.id,
                    "memory_id": r.memory_id,
                    "old_content": r.old_content,
                    "new_content": r.new_content,
                    "source": r.source,
                    "corrected_at": r.corrected_at,
                })
            return results

        except Exception as e:
            logger.error("获取纠错记录失败: %s", e)
            return []

    # ──────────────────────────────────────────
    #  主动回忆（发现长期未访问的重要记忆）
    # ──────────────────────────────────────────

    def get_dormant_memories(
        self,
        min_days: int = 14,
        min_importance: float = 0.6,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """获取长期未被访问但重要性较高的记忆（用于主动回忆）。

        筛选条件：
        1. 超过 min_days 天未被访问
        2. 重要性 ≥ min_importance
        3. 按重要性 × 时间加权排序，返回 top limit 条

        Args:
            min_days: 最小未访问天数。
            min_importance: 最低重要性。
            limit: 返回数量上限。

        Returns:
            符合条件的记忆列表。
        """
        with Session(self._db_engine) as session:
            statement = select(MemoryRecord).where(
                MemoryRecord.user_id == self._user_id
            )
            records = session.exec(statement).all()

        now_ts = int(time.time())
        candidates: list[dict[str, Any]] = []

        for r in records:
            days_since = (now_ts - r.last_access) / 86400.0
            if days_since < min_days or r.importance < min_importance:
                continue
            # 加权分数：越久没提 + 越重要 → 越应该主动回忆
            weight = r.importance * (days_since / min_days)
            candidates.append({
                "id": r.id,
                "content": r.content,
                "category": r.category,
                "importance": r.importance,
                "days_since_access": days_since,
                "weight": weight,
            })

        # 按权重降序排列
        candidates.sort(key=lambda x: x["weight"], reverse=True)
        return candidates[:limit]

    # ──────────────────────────────────────────
    #  统计
    # ──────────────────────────────────────────

    @property
    def total_count(self) -> int:
        """ChromaDB 中的记忆总数。"""
        return self._collection.count()

    # ──────────────────────────────────────────
    #  关闭
    # ──────────────────────────────────────────

    def shutdown(self) -> None:
        """等待所有异步任务完成并关闭资源。

        必须在程序退出前调用。
        """
        self._executor.shutdown(wait=True)
        logger.info("长期记忆系统已关闭（异步任务已全部完成）")
