"""
知屿 (Zhiyu) 记忆图谱模块

管理记忆之间的关联关系，提供图谱存储、查询和可视化数据。
使用 LLM 在新记忆写入后自动发现与已有记忆的关联。

关联类型：
- cause_effect: 因果关系
- temporal: 时序关系
- belongs_to: 归属关系
- related_to: 一般相关
"""

import json
import logging
import re
from typing import Any

from sqlmodel import select, Session
from memory.models import MemoryLink, get_engine, MemoryRecord
from config import get_runtime_db_path

logger = logging.getLogger(__name__)

# 有效关联类型
VALID_RELATION_TYPES = {"cause_effect", "temporal", "belongs_to", "related_to"}

# 关联类型中文映射
RELATION_LABELS = {
    "cause_effect": "因果关系",
    "temporal": "时序关系",
    "belongs_to": "归属关系",
    "related_to": "相关",
}


class MemoryGraph:
    """记忆图谱管理器。

    存储和查询记忆之间的关联关系。
    支持通过 LLM 自动发现新记忆与已有记忆的关联。

    Args:
        user_id: 用户唯一标识。
    """

    def __init__(self, user_id: str = "default") -> None:
        self._user_id = user_id
        self._engine = get_engine(get_runtime_db_path())

    # ── 关联写入 ──────────────────────────────────

    def add_link(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        reason: str = "",
    ) -> bool:
        """添加一条记忆关联。

        Args:
            source_id: 源记忆 ID。
            target_id: 目标记忆 ID。
            relation_type: 关联类型。
            reason: 关联原因说明。

        Returns:
            是否添加成功。
        """
        if source_id == target_id:
            return False  # 不允许自关联

        if relation_type not in VALID_RELATION_TYPES:
            relation_type = "related_to"

        # 检查是否已存在
        if self._link_exists(source_id, target_id):
            return False

        try:
            from uuid import uuid4
            link = MemoryLink(
                id=str(uuid4()),
                source_id=source_id,
                target_id=target_id,
                relation_type=relation_type,
                reason=reason,
                user_id=self._user_id,
            )
            with Session(self._engine) as session:
                session.add(link)
                session.commit()
            logger.debug(
                "记忆关联: %s → %s (%s)", source_id[:8], target_id[:8], relation_type,
            )
            return True
        except Exception as e:
            logger.error("添加记忆关联失败: %s", e)
            return False

    def _link_exists(self, source_id: str, target_id: str) -> bool:
        """检查两个记忆之间是否已有关联。"""
        with Session(self._engine) as session:
            statement = select(MemoryLink).where(
                MemoryLink.user_id == self._user_id,
                MemoryLink.source_id == source_id,
                MemoryLink.target_id == target_id,
            )
            return session.exec(statement).first() is not None

    # ── 关联查询 ──────────────────────────────────

    def get_linked_memories(
        self, memory_id: str, direction: str = "both",
    ) -> list[dict[str, Any]]:
        """获取与指定记忆关联的其他记忆。

        Args:
            memory_id: 记忆 ID。
            direction: "outgoing"（从该记忆出发）、"incoming"（指向该记忆）、"both"（双向）。

        Returns:
            关联记忆列表，每项包含 target_id/source_id、content、relation_type、reason。
        """
        links: list[dict[str, Any]] = []

        with Session(self._engine) as session:
            if direction in ("outgoing", "both"):
                statement = select(MemoryLink).where(
                    MemoryLink.user_id == self._user_id,
                    MemoryLink.source_id == memory_id,
                )
                for link in session.exec(statement).all():
                    links.append(self._link_to_dict(link, "outgoing"))

            if direction in ("incoming", "both"):
                statement = select(MemoryLink).where(
                    MemoryLink.user_id == self._user_id,
                    MemoryLink.target_id == memory_id,
                )
                for link in session.exec(statement).all():
                    links.append(self._link_to_dict(link, "incoming"))

        # 补充关联记忆的内容
        self._enrich_with_content(links)

        return links

    def _link_to_dict(self, link: MemoryLink, direction: str) -> dict[str, Any]:
        """将 MemoryLink 转为字典。"""
        if direction == "outgoing":
            return {
                "linked_id": link.target_id,
                "relation_type": link.relation_type,
                "reason": link.reason,
                "direction": "outgoing",
            }
        else:
            return {
                "linked_id": link.source_id,
                "relation_type": link.relation_type,
                "reason": link.reason,
                "direction": "incoming",
            }

    def _enrich_with_content(self, links: list[dict[str, Any]]) -> None:
        """为关联列表中的 linked_id 补充记忆内容。"""
        if not links:
            return

        ids_to_lookup = {link["linked_id"] for link in links}
        content_map: dict[str, str] = {}

        with Session(self._engine) as session:
            for mem_id in ids_to_lookup:
                record = session.get(MemoryRecord, mem_id)
                if record:
                    content_map[mem_id] = record.content

        for link in links:
            link["content"] = content_map.get(link["linked_id"], "")

    # ── 图谱数据（供可视化使用）──────────────────

    def get_graph_data(self) -> dict[str, Any]:
        """获取完整的图谱数据，用于可视化。

        Returns:
            包含 nodes（节点）和 edges（边）的字典。
        """
        # 收集所有涉及的记忆 ID
        all_ids: set[str] = set()

        with Session(self._engine) as session:
            statement = select(MemoryLink).where(
                MemoryLink.user_id == self._user_id,
            )
            links = session.exec(statement).all()

            edges = []
            for link in links:
                all_ids.add(link.source_id)
                all_ids.add(link.target_id)
                edges.append({
                    "source": link.source_id,
                    "target": link.target_id,
                    "relation": link.relation_type,
                    "label": RELATION_LABELS.get(link.relation_type, link.relation_type),
                    "reason": link.reason,
                })

        # 获取节点信息
        nodes = []
        with Session(self._engine) as session:
            for mem_id in all_ids:
                record = session.get(MemoryRecord, mem_id)
                if record:
                    nodes.append({
                        "id": record.id,
                        "content": record.content[:60],  # 截断展示
                        "category": record.category,
                        "importance": record.importance,
                    })

        return {
            "nodes": nodes,
            "edges": edges,
            "stats": {
                "node_count": len(nodes),
                "edge_count": len(edges),
            },
        }

    # ── 统计 ──────────────────────────────────────

    @property
    def total_links(self) -> int:
        """关联总数。"""
        with Session(self._engine) as session:
            statement = select(MemoryLink).where(
                MemoryLink.user_id == self._user_id,
            )
            return len(session.exec(statement).all())

    # ── 删除 ──────────────────────────────────────

    def delete_links_for_memory(self, memory_id: str) -> int:
        """删除与指定记忆关联的所有边。

        Args:
            memory_id: 记忆 ID。

        Returns:
            删除的关联数量。
        """
        count = 0
        with Session(self._engine) as session:
            # 删除 outgoing
            statement = select(MemoryLink).where(
                MemoryLink.user_id == self._user_id,
                MemoryLink.source_id == memory_id,
            )
            for link in session.exec(statement).all():
                session.delete(link)
                count += 1

            # 删除 incoming
            statement = select(MemoryLink).where(
                MemoryLink.user_id == self._user_id,
                MemoryLink.target_id == memory_id,
            )
            for link in session.exec(statement).all():
                session.delete(link)
                count += 1

            session.commit()

        if count > 0:
            logger.info("已删除记忆 %s 的 %d 条关联", memory_id[:8], count)
        return count
