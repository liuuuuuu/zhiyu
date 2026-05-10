"""
知屿 (Zhiyu) 降级期间待向量化记忆补充工具

在 Embedding API 恢复后，扫描降级期间写入的记忆（embedding 缺失），
补充向量化并写入 ChromaDB。

使用方式：
    python tools/reindex_pending.py
    python tools/reindex_pending.py --user_id default
"""

import argparse
import logging
import sys
from pathlib import Path

# 确保项目根目录在 Python 路径中
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings, get_runtime_db_path
from core.llm_client import LLMClient
from memory.models import MemoryRecord, get_engine, init_db, Session

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def reindex_pending(user_id: str = "default") -> dict:
    """扫描并补充缺失向量的记忆。

    查找 ChromaDB 中不存在的记忆记录，重新生成 embedding 并写入。

    Args:
        user_id: 用户 ID。

    Returns:
        操作结果统计。
    """
    import chromadb

    settings.ensure_data_dirs()
    init_db(get_runtime_db_path())

    llm = LLMClient(settings)
    db_engine = get_engine(get_runtime_db_path())

    collection_name = f"zhiyu_memories_{user_id}"
    chroma_client = chromadb.PersistentClient(
        path=settings.chroma_persist_dir,
        settings=chromadb.Settings(anonymized_telemetry=False),
    )

    try:
        collection = chroma_client.get_collection(name=collection_name)
    except Exception:
        logger.error("ChromaDB 集合 %s 不存在", collection_name)
        return {"error": "collection_not_found", "reindexed": 0}

    # 获取 ChromaDB 中所有 ID
    existing_ids = set()
    try:
        batch = collection.get(include=[])
        existing_ids = set(batch.get("ids", []))
    except Exception:
        pass

    # 从 SQLite 获取所有记忆
    with Session(db_engine) as session:
        from sqlmodel import select
        statement = select(MemoryRecord).where(MemoryRecord.user_id == user_id)
        records = session.exec(statement).all()

    missing_records = [r for r in records if r.id not in existing_ids]
    total = len(records)
    missing = len(missing_records)

    logger.info("总记忆: %d 条, ChromaDB 已有: %d 条, 待补充: %d 条", total, len(existing_ids), missing)

    if missing == 0:
        logger.info("所有记忆均已向量化，无需补充")
        return {"total": total, "existing": len(existing_ids), "reindexed": 0}

    reindexed = 0
    failed = 0

    for record in missing_records:
        try:
            embedding = llm.get_embedding(record.content)

            import json
            keywords_str = record.keywords if hasattr(record, 'keywords') else ""
            metadata = {
                "importance": record.importance,
                "category": record.category,
                "created_at": record.created_at,
                "last_access": record.last_access,
                "access_count": record.access_count,
            }
            if keywords_str:
                metadata["keywords"] = keywords_str

            collection.add(
                ids=[record.id],
                documents=[record.content],
                embeddings=[embedding],
                metadatas=[metadata],
            )
            reindexed += 1
            logger.info("补充向量化 [%s]: %s", record.id[:8], record.content[:40])

        except Exception as e:
            failed += 1
            logger.error("补充向量化失败 [%s]: %s", record.id[:8], e)

    logger.info("补充完成: 成功 %d 条, 失败 %d 条", reindexed, failed)
    return {
        "total": total,
        "existing": len(existing_ids),
        "missing": missing,
        "reindexed": reindexed,
        "failed": failed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="补充降级期间缺失的向量")
    parser.add_argument("--user_id", default="default", help="用户 ID")
    args = parser.parse_args()

    result = reindex_pending(args.user_id)
    print(f"\n结果: {result}")
