"""
知屿 (Zhiyu) 记忆导出/导入模块

将长期记忆（SQLite + ChromaDB 结构化数据）导出为 JSON 文件，
支持按分类过滤和增量导出。导入时自动去重和重新向量化。
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from memory.long_term import LongTermMemory

logger = logging.getLogger(__name__)

# 导出格式版本号
EXPORT_VERSION = "1.0"


def export_memories(
    ltm: LongTermMemory,
    filepath: str | Path,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """将长期记忆导出为 JSON 文件。

    导出格式为 JSON，包含元信息和记忆列表。
    每条记忆包含完整的结构化数据（不含 embedding 向量）。

    Args:
        ltm: LongTermMemory 实例。
        filepath: 导出文件路径（.json）。
        categories: 可选的分类过滤列表，None 表示全部导出。

    Returns:
        导出结果摘要 {"count": int, "filepath": str, "categories": list[str]}。
    """
    filepath = Path(filepath)
    all_memories = ltm.list_all()

    # 按分类过滤
    if categories:
        cat_set = set(categories)
        memories = [m for m in all_memories if m["category"] in cat_set]
    else:
        memories = all_memories

    # 构建导出数据
    export_data = {
        "version": EXPORT_VERSION,
        "exported_at": datetime.now().isoformat(),
        "total_count": len(memories),
        "memories": [
            {
                "id": m["id"],
                "content": m["content"],
                "category": m["category"],
                "importance": m["importance"],
                "created_at": m["created_at"],
                "last_access": m["last_access"],
                "access_count": m["access_count"],
            }
            for m in memories
        ],
    }

    # 写入文件
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)

    exported_cats = sorted(set(m["category"] for m in memories))
    logger.info(
        "已导出 %d 条记忆到 %s（分类: %s）",
        len(memories), filepath, ", ".join(exported_cats),
    )

    return {
        "count": len(memories),
        "filepath": str(filepath),
        "categories": exported_cats,
    }


def import_memories(
    ltm: LongTermMemory,
    filepath: str | Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """从 JSON 文件导入记忆。

    导入时会对每条记忆重新向量化，以适应当前的 Embedding 模型。
    支持去重：如果已有记忆的 content 与导入记忆高度相似（余弦 > 0.85），
    则跳过该条（除非 overwrite=True）。

    Args:
        ltm: LongTermMemory 实例。
        filepath: 导入文件路径（.json）。
        overwrite: 是否覆盖已有相似记忆。

    Returns:
        导入结果摘要 {"total": int, "imported": int, "skipped": int, "failed": int}。
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"导入文件不存在: {filepath}")

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 版本检查
    version = data.get("version", "0.0")
    if version != EXPORT_VERSION:
        logger.warning(
            "导入文件版本 %s 与当前版本 %s 不匹配，可能存在兼容性问题",
            version, EXPORT_VERSION,
        )

    memories = data.get("memories", [])
    if not memories:
        return {"total": 0, "imported": 0, "skipped": 0, "failed": 0}

    imported = 0
    skipped = 0
    failed = 0
    now_ts = int(time.time())

    for mem in memories:
        mem_id = mem.get("id", "")
        content = mem.get("content", "")
        category = mem.get("category", "fact")
        importance = mem.get("importance", 0.5)

        if not content.strip():
            skipped += 1
            continue

        try:
            if not overwrite:
                # 检查是否已有相似记忆
                embedding = ltm._llm.get_embedding(content)
                existing = ltm.check_similarity(content, embedding)
                if existing:
                    logger.debug("跳过相似记忆: %s (相似度 %.2f)", content[:50], existing["similarity"])
                    skipped += 1
                    continue

                # 写入（使用原始 ID 保持一致性）
                ltm.write([{
                    "id": mem_id,
                    "content": content,
                    "category": category,
                    "importance": importance,
                    "created_at": mem.get("created_at", now_ts),
                    "last_access": mem.get("last_access", now_ts),
                    "access_count": mem.get("access_count", 0),
                }])
            else:
                # 覆盖模式：先删除旧版，再写入新版
                try:
                    ltm.delete_by_id(mem_id)
                except Exception:
                    pass  # ID 不存在，忽略

                ltm.write([{
                    "id": mem_id,
                    "content": content,
                    "category": category,
                    "importance": importance,
                    "created_at": mem.get("created_at", now_ts),
                    "last_access": mem.get("last_access", now_ts),
                    "access_count": mem.get("access_count", 0),
                }])

            imported += 1

        except Exception as e:
            logger.error("导入记忆失败 [%s]: %s", content[:50], e)
            failed += 1

    result = {
        "total": len(memories),
        "imported": imported,
        "skipped": skipped,
        "failed": failed,
    }
    logger.info(
        "导入完成: 总计 %d, 成功 %d, 跳过 %d, 失败 %d",
        len(memories), imported, skipped, failed,
    )
    return result
