# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestMemoryPortability:
    """记忆导出/导入测试。"""

    def _get_ltm_and_tempdir(self, tmp_path):
        """创建使用临时目录的 LongTermMemory。"""
        from unittest.mock import MagicMock
        from memory.long_term import LongTermMemory

        mock_llm = MagicMock()

        # 每次调用 get_embedding 返回不同的向量（避免去重误判）
        _call_count = [0]
        def _mock_embedding(text):
            _call_count[0] += 1
            # 不同文本返回不同向量
            seed = hash(text)
            base = [0.0] * 1024
            base[seed % 1024] = 1.0
            base[(seed * 3) % 1024] = 0.5
            return base
        mock_llm.get_embedding.side_effect = _mock_embedding

        db_path = str(tmp_path / "test.db")
        chroma_dir = str(tmp_path / "chroma")

        # 确保目录存在
        import os
        os.makedirs(chroma_dir, exist_ok=True)

        ltm = LongTermMemory.__new__(LongTermMemory)
        ltm._llm = mock_llm
        ltm._user_id = "test"
        ltm._memory_config = None  # Phase 5: config layered injection

        from memory.models import create_engine
        ltm._db_engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
        from sqlmodel import SQLModel
        SQLModel.metadata.create_all(ltm._db_engine)

        import chromadb
        ltm._chroma_client = chromadb.PersistentClient(
            path=chroma_dir,
            settings=chromadb.Settings(anonymized_telemetry=False),
        )
        ltm._collection = ltm._chroma_client.get_or_create_collection(
            name="zhiyu_memories",
            metadata={"hnsw:space": "cosine"},
        )
        from concurrent.futures import ThreadPoolExecutor
        ltm._executor = ThreadPoolExecutor(max_workers=1)
        ltm._embedding_guard = None  # Phase 9: 默认无降级守护
        return ltm

    def test_export_and_import(self, tmp_path):
        from memory.portability import export_memories, import_memories
        import json

        ltm = self._get_ltm_and_tempdir(tmp_path)

        # 写入几条记忆
        ltm.write([
            {"id": "test-1", "content": "用户叫小明", "category": "identity", "importance": 0.9,
             "created_at": 1000, "last_access": 1000, "access_count": 0},
            {"id": "test-2", "content": "用户喜欢猫", "category": "preference", "importance": 0.7,
             "created_at": 2000, "last_access": 2000, "access_count": 0},
        ])

        # 导出
        export_path = tmp_path / "export.json"
        result = export_memories(ltm, export_path)
        assert result["count"] == 2
        assert export_path.exists()

        # 验证 JSON 格式
        with open(export_path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["version"] == "1.0"
        assert len(data["memories"]) == 2

        # 导入到新的 LTM
        ltm2 = self._get_ltm_and_tempdir(tmp_path / "import_test")
        result2 = import_memories(ltm2, export_path)
        assert result2["imported"] == 2
        assert result2["skipped"] == 0
        assert ltm2.total_count == 2

    def test_import_skip_duplicate(self, tmp_path):
        from memory.portability import export_memories, import_memories

        ltm = self._get_ltm_and_tempdir(tmp_path)

        # 先写入一条
        ltm.write([
            {"id": "dup-1", "content": "用户叫小明", "category": "identity", "importance": 0.9,
             "created_at": 1000, "last_access": 1000, "access_count": 0},
        ])

        # 导出
        export_path = tmp_path / "export.json"
        export_memories(ltm, export_path)

        # 再次导入同一个文件（应跳过重复）
        result = import_memories(ltm, export_path)
        assert result["skipped"] >= 1
        assert result["imported"] == 0

    def test_import_preserves_timestamps_and_access_count(self, tmp_path):
        from memory.portability import export_memories, import_memories

        ltm = self._get_ltm_and_tempdir(tmp_path)

        ltm.write([{
            "id": "meta-1",
            "content": "用户在上海工作",
            "category": "fact",
            "importance": 0.8,
            "created_at": 123456,
            "last_access": 123999,
            "access_count": 7,
            "keywords": ["上海", "工作"],
        }])

        export_path = tmp_path / "meta_export.json"
        export_memories(ltm, export_path)

        ltm2 = self._get_ltm_and_tempdir(tmp_path / "meta_import")
        result = import_memories(ltm2, export_path)
        assert result["imported"] == 1

        records = ltm2.list_all()
        assert len(records) == 1
        assert records[0]["created_at"] == 123456
        assert records[0]["last_access"] == 123999
        assert records[0]["access_count"] == 7

    def test_forget_decay_removal_count_is_accurate(self, tmp_path):
        from memory.models import Session, MemoryRecord

        ltm = self._get_ltm_and_tempdir(tmp_path / "decay")
        now_ts = int(time.time())

        # 直接插入一条应被淘汰的记录：90天+未访问 且 access_count == 0
        stale = MemoryRecord(
            id="stale-1",
            user_id="test",
            content="很久以前的无效记忆",
            category="fact",
            importance=0.5,
            created_at=now_ts - 100 * 86400,
            last_access=now_ts - 100 * 86400,
            access_count=0,
            keywords="",
        )
        with Session(ltm._db_engine) as session:
            session.add(stale)
            session.commit()

        removed = ltm.forget_decay()
        assert removed == 1

        with Session(ltm._db_engine) as session:
            assert session.get(MemoryRecord, "stale-1") is None

    def test_import_file_not_found(self, tmp_path):
        from memory.portability import import_memories
        with pytest.raises(FileNotFoundError):
            import_memories(None, tmp_path / "nonexistent.json")
