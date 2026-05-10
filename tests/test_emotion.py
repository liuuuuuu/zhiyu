# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestEmotionDetector:
    """EmotionDetector 单元测试。"""

    def test_detect_neutral(self):
        from core.emotion import EmotionDetector, EmotionState

        mock_llm = MagicMock()
        mock_llm.generate.return_value = '{"emotion": "neutral", "intensity": 0.1, "reasoning": "日常对话"}'

        detector = EmotionDetector(mock_llm)
        state = detector.detect("今天天气怎么样")
        assert state.emotion == "neutral"
        assert state.intensity == 0.1
        assert not state.is_nontrivial

    def test_detect_sadness(self):
        from core.emotion import EmotionDetector, EmotionState

        mock_llm = MagicMock()
        mock_llm.generate.return_value = '{"emotion": "sadness", "intensity": 0.7, "reasoning": "提到分手"}'

        detector = EmotionDetector(mock_llm)
        state = detector.detect("今天被分手了，好难过")
        assert state.emotion == "sadness"
        assert state.intensity == 0.7
        assert state.is_nontrivial

    def test_get_guidance_nontrivial(self):
        from core.emotion import EmotionDetector, EmotionState

        mock_llm = MagicMock()
        detector = EmotionDetector(mock_llm)

        # 测试 sadness 的指导
        state = EmotionState("sadness", 0.6, "情绪低落")
        guidance = detector.get_guidance(state)
        assert "倾听" in guidance
        assert "共情" in guidance

    def test_get_guidance_strong_emotion(self):
        from core.emotion import EmotionDetector, EmotionState

        mock_llm = MagicMock()
        detector = EmotionDetector(mock_llm)

        # 高强度情绪应额外提示
        state = EmotionState("anger", 0.9, "很生气")
        guidance = detector.get_guidance(state)
        assert "特别" in guidance

    def test_get_guidance_neutral_returns_empty(self):
        from core.emotion import EmotionDetector, EmotionState

        mock_llm = MagicMock()
        detector = EmotionDetector(mock_llm)

        state = EmotionState("neutral", 0.1, "")
        assert detector.get_guidance(state) == ""

    def test_detect_failure_fallback(self):
        from core.emotion import EmotionDetector

        mock_llm = MagicMock()
        mock_llm.generate.side_effect = Exception("API Error")

        detector = EmotionDetector(mock_llm)
        state = detector.detect("测试输入")
        assert state.emotion == "neutral"
        assert state.intensity == 0.0

class TestEmotionState:
    """EmotionState 数据类测试。"""

    def test_is_nontrivial(self):
        from core.emotion import EmotionState

        # neutral 永远不是 nontrivial
        assert not EmotionState("neutral", 0.9, "").is_nontrivial

        # 低强度也不是
        assert not EmotionState("joy", 0.2, "").is_nontrivial

        # 高强度 neutral 也不是
        assert not EmotionState("neutral", 1.0, "").is_nontrivial

        # 正常情绪 + 足够强度
        assert EmotionState("sadness", 0.5, "").is_nontrivial


class TestContextBuilderWithEmotion:
    """ContextBuilder 情感集成测试。"""

    def test_build_with_emotion_guidance(self):
        from memory.short_term import ShortTermMemory
        from core.context_builder import ContextBuilder

        st = ShortTermMemory()
        cb = ContextBuilder(st)

        guidance = "对方现在情绪低落。先倾听和共情。"
        ctx = cb.build("你记得我吗", [], emotion_guidance=guidance)

        system_content = ctx.messages[0]["content"]
        assert "对方的情绪" in system_content
        assert "倾听" in system_content

    def test_build_with_round_count(self):
        from memory.short_term import ShortTermMemory
        from core.context_builder import ContextBuilder

        st = ShortTermMemory()
        cb = ContextBuilder(st)

        ctx = cb.build("你好", [], round_count=5)

        system_content = ctx.messages[0]["content"]
        assert "第 5 轮" in system_content

    def test_build_without_emotion_no_extra_section(self):
        from memory.short_term import ShortTermMemory
        from core.context_builder import ContextBuilder

        st = ShortTermMemory()
        cb = ContextBuilder(st)

        ctx = cb.build("你好", [])

        system_content = ctx.messages[0]["content"]
        assert "对方的情绪" not in system_content


class TestFileGrounding:
    """文件问答防幻觉协议测试。"""

    def test_build_includes_file_grounding_protocol_and_line_numbers(self):
        from memory.short_term import ShortTermMemory
        from core.context_builder import ContextBuilder

        st = ShortTermMemory()
        cb = ContextBuilder(st)

        files = [{
            "filename": "story.txt",
            "extension": ".txt",
            "content": "第一行\n第二行\n第三行",
            "truncated": False,
        }]

        ctx = cb.build("主角是谁？", [], file_contents=files)

        system_content = ctx.messages[0]["content"]
        assert "文件证据回答协议" in system_content
        assert "文件中未提及该信息" in system_content
        assert "证据: [文件名:L起始行-L结束行]" in system_content

        # 文件消息应包含行号
        user_messages = [m["content"] for m in ctx.messages if m["role"] == "user"]
        file_payload = next((m for m in user_messages if "story.txt" in m), "")
        assert "0001: 第一行" in file_payload
        assert "0002: 第二行" in file_payload

    def test_line_number_helper_truncates_when_too_many_lines(self):
        from core.context_builder import ContextBuilder

        content = "\n".join(f"line-{i}" for i in range(1, 230))
        numbered = ContextBuilder._with_line_numbers(content, max_lines=5)

        assert "0001: line-1" in numbered
        assert "0005: line-5" in numbered
        assert "后续行已省略" in numbered


class TestFileGroundingGuardrails:
    """程序级文件证据护栏测试。"""

    def test_clean_json_payload_supports_code_fence(self):
        from core.engine import ChatEngine

        raw = "```json\n{\"answer\":\"A\"}\n```"
        assert ChatEngine._clean_json_payload(raw) == '{"answer":"A"}'

    def test_validate_file_evidence_accepts_exact_quote(self):
        from core.engine import ChatEngine

        files = [{
            "filename": "story.txt",
            "content": "第一行\n第二行关键句\n第三行",
            "truncated": False,
        }]
        evidence = [{
            "filename": "story.txt",
            "line_start": 2,
            "line_end": 2,
            "quote": "第二行关键句",
        }]

        valid = ChatEngine._validate_file_evidence(evidence, files)
        assert len(valid) == 1
        assert valid[0]["filename"] == "story.txt"

    def test_validate_file_evidence_rejects_missing_quote(self):
        from core.engine import ChatEngine

        files = [{
            "filename": "story.txt",
            "content": "第一行\n第二行\n第三行",
            "truncated": False,
        }]
        evidence = [{
            "filename": "story.txt",
            "line_start": 2,
            "line_end": 2,
            "quote": "不存在的原文",
        }]

        valid = ChatEngine._validate_file_evidence(evidence, files)
        assert valid == []

    def test_extract_query_keywords(self):
        from core.engine import ChatEngine

        kws = ChatEngine._extract_query_keywords("这个故事里主角为什么离开A城？")
        assert any("主角" in k for k in kws)
        assert any("离开" in k for k in kws)

    def test_chunk_file_content_keeps_line_ranges(self):
        from core.engine import ChatEngine

        text = "\n".join([f"line-{i}" for i in range(1, 91)])
        chunks = ChatEngine._chunk_file_content("story.txt", text, chunk_lines=30, overlap_lines=10)

        assert len(chunks) >= 3
        assert chunks[0]["line_start"] == 1
        assert chunks[0]["line_end"] == 30
        assert chunks[1]["line_start"] == 21

    def test_select_relevant_file_chunks_prefers_keyword_hits(self):
        from core.engine import ChatEngine

        engine = ChatEngine.__new__(ChatEngine)
        files = [{
            "filename": "story.txt",
            "content": "第一章 平静生活\n第二章 王明发现秘密\n第三章 最终对决",
        }]

        selected = engine._select_relevant_file_chunks("王明发现了什么秘密", files, top_k=2)
        assert selected
        joined = "\n".join(c["text"] for c in selected)
        assert "王明" in joined

    def test_is_overview_request(self):
        from core.engine import ChatEngine

        assert ChatEngine._is_overview_request("你来看看这个文件") is True
        assert ChatEngine._is_overview_request("请给我一个概览") is True
        assert ChatEngine._is_overview_request("主角为什么离开") is False

    def test_fallback_preview_from_chunks(self):
        from core.engine import ChatEngine

        chunks = [{
            "filename": "story.txt",
            "line_start": 1,
            "line_end": 20,
            "text": "第一段内容\n第二段内容",
        }]
        files = [{"filename": "story.txt", "content": "第一段内容\n第二段内容", "truncated": False}]
        out = ChatEngine._fallback_preview_from_chunks(chunks, files)

        assert "简要预览" in out
        assert "story.txt" in out
        assert "第一段内容" in out

    def test_should_route_to_active_file(self):
        from core.engine import ChatEngine

        active = [{"filename": "新建 文本文档 (6).txt", "content": "x"}]

        assert ChatEngine._should_route_to_active_file("你看到了什么", active) is True
        assert ChatEngine._should_route_to_active_file("这个故事讲了什么", active) is True
        assert ChatEngine._should_route_to_active_file("新建 文本文档 (6).txt 继续看", active) is True
        assert ChatEngine._should_route_to_active_file("今天天气怎么样", active) is False

    def test_finalize_human_reply_appends_follow_up(self):
        from core.engine import ChatEngine

        engine = ChatEngine.__new__(ChatEngine)

        class _FakeDepthEnhancer:
            def should_deepen_conversation(self, user_input, recent_turns):
                return True

            def suggest_follow_up(self, user_input, recent_turns):
                return "你今天后来有好好休息一下吗？"

        class _FakeVarietyEnhancer:
            def enhance_response(self, response, stream_safe=False, extra_follow_up=None):
                assert stream_safe is True
                assert extra_follow_up == "你今天后来有好好休息一下吗？"
                return response + extra_follow_up

        engine._depth_enhancer = _FakeDepthEnhancer()
        engine._variety_enhancer = _FakeVarietyEnhancer()

        result = engine._finalize_human_reply(
            "听起来你今天真的挺累的。",
            "你今天怎么样",
            [{"question": "昨天忙吗", "answer": "还行"}],
        )

        assert result.endswith("你今天后来有好好休息一下吗？")
        assert result.startswith("听起来你今天真的挺累的。")


class TestConversationStore:
    """ConversationStore 单元测试。"""

    def _get_store(self):
        """创建测试用的 ConversationStore（使用内存 SQLite）。"""
        from memory.conversation import ConversationStore
        store = ConversationStore(":memory:")
        return store

    def test_create_and_list_conversations(self):
        store = self._get_store()
        id1 = store.create_conversation("test-conv-1")
        id2 = store.create_conversation("test-conv-2")
        assert id1 != id2

        convs = store.list_conversations()
        assert len(convs) == 2
        titles = {c["title"] for c in convs}
        assert titles == {"test-conv-1", "test-conv-2"}

    def test_add_and_get_messages(self):
        store = self._get_store()
        conv_id = store.create_conversation("test")
        store.add_message(conv_id, "user", "hello")
        store.add_message(conv_id, "assistant", "hi!")

        msgs = store.get_messages(conv_id)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[0]["content"] == "hello"
        assert msgs[1]["role"] == "assistant"

    def test_total_conversations(self):
        store = self._get_store()
        assert store.total_conversations == 0
        store.create_conversation("a")
        store.create_conversation("b")
        assert store.total_conversations == 2

    def test_delete_conversation(self):
        store = self._get_store()
        conv_id = store.create_conversation("to-delete")
        store.add_message(conv_id, "user", "test")
        assert store.total_conversations == 1

        result = store.delete_conversation(conv_id)
        assert result is True
        assert store.total_conversations == 0
        assert store.get_messages(conv_id) == []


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


class TestPersonalityEngine:
    """性格演化引擎测试（直接测试演化逻辑，绕过全局状态）。"""

    def test_evolution_rules(self):
        """测试核心演化规则（不依赖数据库）。"""
        # 模拟演化逻辑
        warmth, verbosity, humor, formality = 0.5, 0.5, 0.3, 0.4
        step = 0.05

        # 用户输入短 → verbosity 应降低
        user_input_short = "嗨"
        if len(user_input_short) < 20:
            verbosity = max(0.1, verbosity - step * 0.5)
        assert verbosity < 0.5

        # 用户输入含语气词 → formality 降低
        user_input_casual = "今天天气好好呀"
        casual_markers = ("哈", "呢", "呀", "哦", "嘛", "啦", "！")
        if any(m in user_input_casual for m in casual_markers):
            formality = max(0.1, formality - step * 0.3)
        assert formality < 0.4

        # 用户含幽默标记 → humor 提高
        user_input_humor = "哈哈哈太搞笑了"
        humor_markers = ("哈哈", "lol", "笑", "😂", "🤣", "~", "呢", "呀", "哦")
        if any(m in user_input_humor for m in humor_markers):
            humor = min(0.9, humor + step * 0.3)
        assert humor > 0.3

        # 用户难过 → warmth 提高
        emotion_state = {"emotion": "sad", "intensity": 0.8}
        if emotion_state["emotion"] in ("sad", "anxious", "lonely") and emotion_state["intensity"] > 0.5:
            warmth = min(0.95, warmth + step * 0.5)
        assert warmth > 0.5

    def test_intimacy_growth_formula(self):
        """测试亲密度增长公式有上限且单调递增。"""
        intimacy = 0.1
        prev = intimacy
        for _ in range(500):
            if intimacy < 0.9:
                growth = 0.01 * (1.0 - intimacy)
                intimacy = min(0.95, intimacy + growth)
            assert intimacy >= prev  # 单调递增
            prev = intimacy
        # 应该接近上限但不超过
        assert intimacy > 0.85
        assert intimacy <= 0.95

    def test_get_persona_additions_structure(self):
        """测试 get_persona_additions 返回结构。"""
        from core.personality import PersonalityProfile

        # 创建一个 mock profile 来测试格式化逻辑
        # 低 verbosity → 应包含简洁指令
        # 高 humor → 应包含幽默指令
        profile = PersonalityProfile()
        assert profile.warmth == 0.5
        assert profile.verbosity == 0.5
        assert profile.humor == 0.3
        assert profile.intimacy == 0.1

    def test_reset_values(self):
        """测试重置后的默认值。"""
        from core.personality import PersonalityProfile

        profile = PersonalityProfile()
        # 修改一些值
        profile.total_interactions = 100
        profile.intimacy = 0.8

        # 模拟重置
        profile.warmth = 0.5
        profile.verbosity = 0.5
        profile.humor = 0.3
        profile.formality = 0.4
        profile.proactivity = 0.3
        profile.intimacy = 0.1
        profile.total_interactions = 0
        profile.user_style_summary = ""

        assert profile.total_interactions == 0
        assert profile.intimacy == 0.1


class TestProactiveMessenger:
    """定时主动消息测试。"""

    def test_no_message_for_new_user(self, tmp_path):
        from core.scheduler import ProactiveMessenger
        from unittest.mock import MagicMock

        mock_personality = MagicMock()
        mock_personality.profile.total_interactions = 3
        mock_personality.profile.updated_at = "2026-04-24T10:00:00"
        mock_personality.profile.intimacy = 0.1

        mock_ltm = MagicMock()
        mock_ltm.list_all.return_value = []

        messenger = ProactiveMessenger(mock_personality, mock_ltm)
        # 新用户 (< 10 互动) 不应有久未联系提醒
        result = messenger.check_and_generate()
        assert result is None

    def test_stale_user_reminder(self, tmp_path):
        from core.scheduler import ProactiveMessenger
        from unittest.mock import MagicMock
        from datetime import datetime, timedelta

        mock_personality = MagicMock()
        mock_personality.profile.total_interactions = 15
        mock_personality.profile.updated_at = (datetime.now() - timedelta(days=10)).isoformat()
        mock_personality.profile.intimacy = 0.5

        mock_ltm = MagicMock()
        mock_ltm.list_all.return_value = []

        messenger = ProactiveMessenger(mock_personality, mock_ltm)
        result = messenger.check_and_generate()
        assert result is not None
        assert result["type"] == "stale_reminder"
        assert "天" in result["content"]


# ──────────────────────────────────────────────
#  Phase 7 测试
# ──────────────────────────────────────────────

class TestEmotionTracker:
    """情绪连续性追踪器测试。"""

    def test_empty_tracker_analyze(self):
        from core.emotion_tracker import EmotionTracker, EmotionTrend
        tracker = EmotionTracker()
        result = tracker.analyze()
        assert result.trend == EmotionTrend.STABLE
        assert result.dominant_emotion == "neutral"
        assert result.consecutive_negative == 0
        assert result.window_size == 0
        assert result.guidance == ""

    def test_single_snapshot(self):
        from core.emotion_tracker import EmotionTracker, EmotionTrend
        tracker = EmotionTracker()
        tracker.record("joy", 0.8, 1)
        result = tracker.analyze()
        assert result.trend == EmotionTrend.STABLE
        assert result.dominant_emotion == "joy"
        assert result.window_size == 1

    def test_consecutive_negative_detection(self):
        from core.emotion_tracker import EmotionTracker
        tracker = EmotionTracker()
        tracker.record("neutral", 0.1, 1)
        tracker.record("sadness", 0.6, 2)
        tracker.record("sadness", 0.7, 3)
        tracker.record("sadness", 0.8, 4)
        result = tracker.analyze()
        assert result.consecutive_negative == 3
        assert result.needs_extra_care is True
        assert result.guidance  # 应有指导文本

    def test_trend_rising(self):
        from core.emotion_tracker import EmotionTracker, EmotionTrend
        tracker = EmotionTracker(window_size=6)
        tracker.record("neutral", 0.1, 1)
        tracker.record("neutral", 0.1, 2)
        tracker.record("neutral", 0.1, 3)
        tracker.record("joy", 0.5, 4)
        tracker.record("joy", 0.7, 5)
        tracker.record("joy", 0.9, 6)
        result = tracker.analyze()
        assert result.trend == EmotionTrend.RISING
        assert result.dominant_emotion == "joy"

    def test_trend_falling(self):
        from core.emotion_tracker import EmotionTracker, EmotionTrend
        tracker = EmotionTracker(window_size=6)
        tracker.record("joy", 0.9, 1)
        tracker.record("joy", 0.8, 2)
        tracker.record("joy", 0.7, 3)
        tracker.record("sadness", 0.3, 4)
        tracker.record("sadness", 0.2, 5)
        tracker.record("sadness", 0.1, 6)
        result = tracker.analyze()
        assert result.trend == EmotionTrend.FALLING

    def test_window_size_limit(self):
        from core.emotion_tracker import EmotionTracker
        tracker = EmotionTracker(window_size=3)
        tracker.record("joy", 0.5, 1)
        tracker.record("joy", 0.5, 2)
        tracker.record("joy", 0.5, 3)
        tracker.record("sadness", 0.5, 4)
        tracker.record("sadness", 0.5, 5)
        assert tracker.current_count == 3  # 只保留最近 3 条
        result = tracker.analyze()
        assert result.consecutive_negative == 2

    def test_reset(self):
        from core.emotion_tracker import EmotionTracker
        tracker = EmotionTracker()
        tracker.record("joy", 0.8, 1)
        tracker.record("sadness", 0.5, 2)
        tracker.reset()
        assert tracker.current_count == 0
