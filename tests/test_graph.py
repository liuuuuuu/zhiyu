# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestMemoryGraph:
    """记忆图谱测试。"""

    def test_add_and_get_link(self, tmp_path):
        import os
        os.environ["ZHIYU_DB"] = str(tmp_path / "test_graph.db")
        try:
            from memory.graph import MemoryGraph
            from memory.models import get_engine
            get_engine(str(tmp_path / "test_graph.db"))

            graph = MemoryGraph(user_id="test_graph")
            result = graph.add_link("mem1", "mem2", "cause_effect", "A导致了B")
            assert result is True

            links = graph.get_linked_memories("mem1")
            assert len(links) == 1
            assert links[0]["linked_id"] == "mem2"
            assert links[0]["relation_type"] == "cause_effect"
        finally:
            os.environ.pop("ZHIYU_DB", None)

    def test_no_self_link(self, tmp_path):
        import os
        os.environ["ZHIYU_DB"] = str(tmp_path / "test_self.db")
        try:
            from memory.graph import MemoryGraph
            from memory.models import get_engine
            get_engine(str(tmp_path / "test_self.db"))

            graph = MemoryGraph(user_id="test_self")
            result = graph.add_link("mem1", "mem1", "related_to")
            assert result is False
        finally:
            os.environ.pop("ZHIYU_DB", None)

    def test_no_duplicate_link(self, tmp_path):
        import os
        os.environ["ZHIYU_DB"] = str(tmp_path / "test_dup.db")
        try:
            from memory.graph import MemoryGraph
            from memory.models import get_engine
            get_engine(str(tmp_path / "test_dup.db"))

            graph = MemoryGraph(user_id="test_dup")
            graph.add_link("mem1", "mem2", "related_to")
            result = graph.add_link("mem1", "mem2", "cause_effect")
            assert result is False  # 不允许重复
        finally:
            os.environ.pop("ZHIYU_DB", None)

    def test_graph_data(self, tmp_path):
        import os
        os.environ["ZHIYU_DB"] = str(tmp_path / "test_gdata.db")
        try:
            from memory.graph import MemoryGraph
            from memory.models import get_engine, MemoryRecord
            from sqlmodel import Session
            db_path = str(tmp_path / "test_gdata.db")
            eng = get_engine(db_path)

            # 创建 MemoryRecord 以便 graph_data 能找到 nodes
            with Session(eng) as session:
                for mid in ["mem1", "mem2", "mem3"]:
                    session.add(MemoryRecord(id=mid, user_id="test_gdata", content=f"记忆{mid}"))
                session.commit()

            graph = MemoryGraph(user_id="test_gdata")
            graph.add_link("mem1", "mem2", "related_to")
            graph.add_link("mem2", "mem3", "cause_effect")

            data = graph.get_graph_data()
            assert data["stats"]["edge_count"] == 2
            assert data["stats"]["node_count"] == 3
        finally:
            os.environ.pop("ZHIYU_DB", None)

    def test_total_links(self, tmp_path):
        import os
        os.environ["ZHIYU_DB"] = str(tmp_path / "test_total.db")
        try:
            from memory.graph import MemoryGraph
            from memory.models import get_engine
            get_engine(str(tmp_path / "test_total.db"))

            graph = MemoryGraph(user_id="test_total")
            assert graph.total_links == 0
            graph.add_link("a", "b", "related_to")
            assert graph.total_links == 1
        finally:
            os.environ.pop("ZHIYU_DB", None)
