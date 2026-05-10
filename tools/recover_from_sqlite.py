"""
知屿 (Zhiyu) ChromaDB 灾备恢复脚本

当 ChromaDB 数据损坏或丢失时，从 SQLite 备份中恢复所有记忆到 ChromaDB。
同时会重新生成向量嵌入。

使用方法：
    python tools/recover_from_sqlite.py [--db-path PATH] [--chroma-dir PATH]

示例：
    python tools/recover_from_sqlite.py
    python tools/recover_from_sqlite.py --db-path data/zhiyu.db --chroma-dir data/chroma_data
"""

import argparse
import logging
import sys
from pathlib import Path

# 将项目根目录加入 Python 路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from core.llm_client import LLMClient
from memory.models import MemoryRecord, get_engine, Session
from sqlmodel import select
import chromadb

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

COLLECTION_NAME = "zhiyu_memories"


def recover(db_path: str, chroma_dir: str) -> None:
    """从 SQLite 恢复记忆到 ChromaDB。

    Args:
        db_path: SQLite 数据库路径。
        chroma_dir: ChromaDB 持久化目录。
    """
    # 初始化数据库
    get_engine(db_path)

    # 初始化 LLM 客户端（用于生成嵌入向量）
    llm_client = LLMClient(settings)

    # 初始化 ChromaDB
    chroma_client = chromadb.PersistentClient(
        path=chroma_dir,
        settings=chromadb.Settings(anonymized_telemetry=False),
    )

    # 获取或重建集合（如果已损坏则删除重建）
    try:
        collection = chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        existing_count = collection.count()
        if existing_count > 0:
            print(f"\nChromaDB 中已有 {existing_count} 条记忆。")
            answer = input("是否清空 ChromaDB 并从 SQLite 完全恢复？(y/N): ").strip().lower()
            if answer != "y":
                print("已取消。")
                return
            chroma_client.delete_collection(COLLECTION_NAME)
            collection = chroma_client.create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
    except Exception as e:
        logger.error("ChromaDB 初始化失败，尝试重建: %s", e)
        try:
            chroma_client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        collection = chroma_client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # 从 SQLite 读取所有记忆
    with Session(get_engine()) as session:
        records = session.exec(select(MemoryRecord)).all()

    if not records:
        print("SQLite 中没有记忆记录，无需恢复。")
        return

    print(f"\n从 SQLite 读取到 {len(records)} 条记忆，开始恢复...")

    success = 0
    failed = 0

    for i, record in enumerate(records, 1):
        try:
            # 生成向量嵌入
            embedding = llm_client.get_embedding(record.content)

            # 写入 ChromaDB
            metadata = {
                "importance": record.importance,
                "category": getattr(record, "category", "fact"),
                "created_at": record.created_at,
                "last_access": record.last_access,
                "access_count": record.access_count,
            }

            collection.add(
                ids=[record.id],
                documents=[record.content],
                embeddings=[embedding],
                metadatas=[metadata],
            )

            success += 1
            print(f"  [{i}/{len(records)}] 恢复成功: {record.content[:40]}...")
        except Exception as e:
            failed += 1
            logger.error("恢复失败 [%s]: %s", record.id, e)

    print(f"\n恢复完成: 成功 {success} 条，失败 {failed} 条")
    print(f"ChromaDB 现有 {collection.count()} 条记忆")


def main():
    parser = argparse.ArgumentParser(description="从 SQLite 恢复记忆到 ChromaDB")
    parser.add_argument(
        "--db-path",
        default=settings.db_path,
        help=f"SQLite 数据库路径 (默认: {settings.db_path})",
    )
    parser.add_argument(
        "--chroma-dir",
        default=settings.chroma_persist_dir,
        help=f"ChromaDB 持久化目录 (默认: {settings.chroma_persist_dir})",
    )
    args = parser.parse_args()
    recover(args.db_path, args.chroma_dir)


if __name__ == "__main__":
    main()
