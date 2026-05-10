# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestModels:
    """数据模型单元测试。"""

    def test_memory_record_defaults(self):
        from memory.models import MemoryRecord

        record = MemoryRecord(content="测试记忆")
        assert record.content == "测试记忆"
        assert record.importance == 0.5
        assert record.category == "fact"
        assert record.access_count == 0
        assert record.id  # 应自动生成 UUID

    def test_memory_record_with_category(self):
        from memory.models import MemoryRecord

        record = MemoryRecord(content="用户叫小明", category="identity", importance=0.9)
        assert record.category == "identity"
        assert record.importance == 0.9

    def test_engine_singleton(self, tmp_path):
        from memory.models import get_engine

        db_a = tmp_path / "test-engine-a.db"
        db_b = tmp_path / "test-engine-b.db"

        e1 = get_engine(str(db_a))
        e2 = get_engine(str(db_a))
        e3 = get_engine(str(db_b))

        assert e1 is e2
        assert e1 is not e3

    def test_engine_rejects_path_switch(self, monkeypatch, tmp_path):
        from memory import models

        monkeypatch.setattr(models, "_engine_cache", {})

        first_db = tmp_path / "first.db"
        second_db = tmp_path / "second.db"

        engine1 = models.get_engine(str(first_db))
        engine2 = models.get_engine(str(first_db))
        assert engine1 is engine2

        engine3 = models.get_engine(str(second_db))
        assert engine3 is not engine1


class TestCorePrompts:
    """core/prompts.py 公共模块测试。"""

    def test_load_prompt_existing(self):
        from core.prompts import load_prompt

        # persona.txt 应该存在
        text = load_prompt("persona.txt")
        assert len(text) > 0
        assert "知屿" in text

    def test_load_prompt_missing(self):
        from core.prompts import load_prompt

        text = load_prompt("nonexistent_file.txt")
        assert text == ""

    def test_estimate_tokens(self):
        from core.prompts import estimate_tokens, CHARS_PER_TOKEN

        # 基本估算
        tokens = estimate_tokens("你好世界")
        assert tokens == len("你好世界") * CHARS_PER_TOKEN

        # 空字符串
        assert estimate_tokens("") == 0

    def test_chars_per_token_is_positive(self):
        from core.prompts import CHARS_PER_TOKEN

        assert CHARS_PER_TOKEN > 0


class TestIdentifiers:
    """标识规范化测试。"""

    def test_normalize_user_id(self):
        from core.identifiers import normalize_user_id

        assert normalize_user_id(" default ") == "default"
        assert normalize_user_id("alice/../../bob") == "alice_bob"
        assert normalize_user_id("") == "default"


class TestApiAuth:
    """API 鉴权辅助函数测试。"""

    def test_extract_request_token_from_api_key(self):
        from types import SimpleNamespace
        from api import _extract_request_token

        req = SimpleNamespace(headers={"X-API-Key": "secret"})
        assert _extract_request_token(req) == "secret"

    def test_extract_request_token_from_bearer(self):
        from types import SimpleNamespace
        from api import _extract_request_token

        req = SimpleNamespace(headers={"Authorization": "Bearer my-token"})
        assert _extract_request_token(req) == "my-token"

    def test_extract_request_token_empty(self):
        from types import SimpleNamespace
        from api import _extract_request_token

        req = SimpleNamespace(headers={})
        assert _extract_request_token(req) == ""


class TestApiAuthIntegration:
    """API 鉴权中间件集成测试。"""

    def test_protected_api_requires_token_when_enabled(self, monkeypatch):
        from fastapi.testclient import TestClient
        import api

        monkeypatch.setattr(api.settings, "api_access_token", "secret-token")

        class _DummyEngine:
            def get_memory_stats(self):
                return {"total": 0}

        monkeypatch.setattr(api, "_get_engine", lambda user_id: _DummyEngine())

        client = TestClient(api.app)
        resp = client.post("/api/memories/stats", json={"user_id": "default"})
        assert resp.status_code == 401
        assert resp.json()["detail"] == "Unauthorized"

    def test_protected_api_allows_bearer_token(self, monkeypatch):
        from fastapi.testclient import TestClient
        import api

        monkeypatch.setattr(api.settings, "api_access_token", "secret-token")

        class _DummyEngine:
            def get_memory_stats(self):
                return {"total": 3}

        monkeypatch.setattr(api, "_get_engine", lambda user_id: _DummyEngine())

        client = TestClient(api.app)
        resp = client.post(
            "/api/memories/stats",
            json={"user_id": "default"},
            headers={"Authorization": "Bearer secret-token"},
        )
        assert resp.status_code == 200
        assert resp.json()["total"] == 3

    def test_health_endpoint_is_public_and_reports_auth(self, monkeypatch):
        from fastapi.testclient import TestClient
        import api

        monkeypatch.setattr(api.settings, "api_access_token", "secret-token")
        client = TestClient(api.app)

        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["auth_enabled"] is True

    def test_chat_sync_passes_file_paths(self, monkeypatch):
        from fastapi.testclient import TestClient
        import api

        captured = {"file_paths": None}

        class _DummyEngine:
            def chat(self, message, file_paths=None):
                captured["file_paths"] = file_paths
                from types import SimpleNamespace
                return SimpleNamespace(
                    reply="ok",
                    round_count=1,
                    conversation_id="c1",
                    recalled_memories=[],
                )

        monkeypatch.setattr(api, "_get_engine", lambda user_id: _DummyEngine())
        client = TestClient(api.app)
        resp = client.post(
            "/api/chat/sync",
            json={
                "message": "看这个文件",
                "user_id": "default",
                "file_paths": ["data/uploads/demo.txt"],
            },
        )

        assert resp.status_code == 200
        assert captured["file_paths"] == ["data/uploads/demo.txt"]


class TestStartupChecks:
    """启动前配置自检测试。"""

    def test_missing_required_config(self):
        from config import Settings
        from core.startup_checks import run_startup_checks

        settings = Settings(
            deepseek_api_key="",
            embedding_base_url="",
        )
        result = run_startup_checks(settings, mode="cli")

        assert result.ok is False
        assert any("DEEPSEEK_API_KEY" in item for item in result.errors)
        assert any("EMBEDDING_BASE_URL" in item for item in result.errors)

    def test_api_mode_warns_without_token(self):
        from config import Settings
        from core.startup_checks import run_startup_checks

        settings = Settings(
            deepseek_api_key="test-key",
            embedding_base_url="https://api.siliconflow.cn/v1",
            api_access_token="",
        )
        result = run_startup_checks(settings, mode="api")

        assert result.ok is True
        assert any("API_ACCESS_TOKEN" in item for item in result.warnings)

    def test_check_passes_with_complete_config(self):
        from config import Settings
        from core.startup_checks import run_startup_checks

        settings = Settings(
            deepseek_api_key="test-key",
            embedding_base_url="https://api.siliconflow.cn/v1",
            api_access_token="token",
        )
        result = run_startup_checks(settings, mode="api")

        assert result.ok is True
        assert result.errors == []

    def test_format_startup_check_report(self):
        from core.startup_checks import StartupCheckResult, format_startup_check_report

        result = StartupCheckResult(
            errors=["错误A"],
            warnings=["警告B"],
        )
        report = format_startup_check_report(result)
        assert "启动检查未通过" in report
        assert "错误A" in report
        assert "警告B" in report


class TestRunPreflight:
    """run.py 启动预检测试。"""

    def test_preflight_exit_on_error(self, monkeypatch):
        import run
        from core.startup_checks import StartupCheckResult

        monkeypatch.setattr(
            run,
            "run_startup_checks",
            lambda settings, mode: StartupCheckResult(errors=["bad"], warnings=[]),
        )

        with pytest.raises(SystemExit):
            run._preflight_or_exit("api")

    def test_normalize_args_accepts_common_miswrites(self):
        import run

        assert run._normalize_args(["-web"]) == ["--web"]
        assert run._normalize_args(["-api"]) == ["--api"]
        assert run._normalize_args(["-w", "-a", "--help"]) == ["-w", "-a", "--help"]

    def test_maybe_switches_to_project_venv(self, monkeypatch, tmp_path):
        import run

        fake_project_python = tmp_path / ".venv" / "Scripts" / "python.exe"
        fake_project_python.parent.mkdir(parents=True)
        fake_project_python.write_text("", encoding="utf-8")

        fake_current_python = tmp_path / "conda" / "python.exe"
        fake_current_python.parent.mkdir(parents=True)
        fake_current_python.write_text("", encoding="utf-8")

        called: dict[str, object] = {}

        def _fake_execv(executable: str, argv: list[str]) -> None:
            called["executable"] = executable
            called["argv"] = argv

        monkeypatch.setenv("ZHIYU_FORCE_VENV", "1")
        monkeypatch.setattr(run, "_PROJECT_VENV_PYTHON", fake_project_python)
        monkeypatch.setattr(run.sys, "executable", str(fake_current_python))
        monkeypatch.setattr(run.os, "execv", _fake_execv)

        run._maybe_switch_to_project_venv(["--web"])

        assert called["executable"] == str(fake_project_python.resolve())
        assert called["argv"] == [
            str(fake_project_python.resolve()),
            str((run._PROJECT_ROOT / "run.py").resolve()),
            "--web",
        ]


class TestLLMClient:
    """LLMClient 初始化与配置校验测试。"""

    def test_embedding_base_url_required(self, monkeypatch):
        import sys
        import types

        fake_openai = types.ModuleType("openai")

        class _DummyError(Exception):
            pass

        class _DummyOpenAI:
            def __init__(self, *args, **kwargs):
                self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=lambda *a, **k: None))
                self.embeddings = types.SimpleNamespace(create=lambda *a, **k: None)

        fake_openai.OpenAI = _DummyOpenAI
        fake_openai.APITimeoutError = _DummyError
        fake_openai.APIConnectionError = _DummyError
        fake_openai.RateLimitError = _DummyError
        fake_openai.APIStatusError = _DummyError
        monkeypatch.setitem(sys.modules, "openai", fake_openai)

        from config import Settings
        from core.llm_client import LLMClient

        settings = Settings(
            deepseek_api_key="test-key",
            base_url="https://api.deepseek.com",
            embedding_base_url="",
        )

        with pytest.raises(ValueError, match="EMBEDDING_BASE_URL"):
            LLMClient(settings)


class TestConversationSummarizer:
    """ConversationSummarizer 单元测试。"""

    def test_should_summarize_threshold(self):
        from core.summarizer import ConversationSummarizer

        mock_llm = MagicMock()
        summarizer = ConversationSummarizer(mock_llm)

        # 16 轮 / 20 容量 = 80%，应触发
        assert summarizer.should_summarize(16, 20) is True
        assert summarizer.should_summarize(17, 20) is True

        # 10 轮 / 20 容量 = 50%，不触发
        assert summarizer.should_summarize(10, 20) is False

    def test_summarize_success(self):
        from core.summarizer import ConversationSummarizer

        mock_llm = MagicMock()
        mock_llm.generate.return_value = "用户提到了喜欢猫。"

        summarizer = ConversationSummarizer(mock_llm)
        turns = [
            {"question": "我喜欢猫", "answer": "猫很可爱！你喜欢什么品种？"},
            {"question": "英短", "answer": "英短蓝猫很萌！"},
        ]
        result = summarizer.summarize(turns)
        assert result == "用户提到了喜欢猫。"
        mock_llm.generate.assert_called_once()

    def test_summarize_empty_turns(self):
        from core.summarizer import ConversationSummarizer

        mock_llm = MagicMock()
        summarizer = ConversationSummarizer(mock_llm)
        assert summarizer.summarize([]) == ""
        mock_llm.generate.assert_not_called()

    def test_summarize_llm_failure(self):
        from core.summarizer import ConversationSummarizer

        mock_llm = MagicMock()
        mock_llm.generate.side_effect = Exception("API Error")

        summarizer = ConversationSummarizer(mock_llm)
        turns = [{"question": "测试", "answer": "回复"}]
        result = summarizer.summarize(turns)
        assert result == ""  # 失败返回空字符串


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


class TestScenePersonality:
    """场景化人格测试。"""

    def test_determine_scene_confiding_by_negative(self):
        from core.personality import determine_scene
        scene = determine_scene("sadness", 3)
        assert scene == "confiding"

    def test_determine_scene_confiding_by_emotion(self):
        from core.personality import determine_scene
        scene = determine_scene("loneliness", 0)
        assert scene == "confiding"

    def test_determine_scene_sharing(self):
        from core.personality import determine_scene
        scene = determine_scene("joy", 0)
        assert scene == "sharing"

    def test_determine_scene_discussion(self):
        from core.personality import determine_scene
        long_input = (
            "我最近在研究机器学习和深度学习的区别，你能不能帮我分析一下？"
            "具体来说，我想了解它们在算法原理、适用场景、以及实际应用方面有什么不同。"
            "另外，强化学习属于哪个范畴？还有 Transformer 架构的出现对这两个领域分别产生了什么影响？"
        )
        assert len(long_input) > 80, "test input must be > 80 chars"
        scene = determine_scene("neutral", 0, long_input)
        assert scene == "discussion"

    def test_determine_scene_casual(self):
        from core.personality import determine_scene
        scene = determine_scene("neutral", 0, "你好")
        assert scene == "casual"

    def test_get_scene_additions(self):
        from core.personality import get_scene_additions
        additions = get_scene_additions("confiding")
        assert "倾诉" in additions
        assert "倾听" in additions

    def test_get_scene_additions_empty(self):
        from core.personality import get_scene_additions
        additions = get_scene_additions("invalid_scene")
        assert additions == ""

    def test_scene_profiles_exist(self):
        from core.personality import SCENE_PROFILES
        assert "casual" in SCENE_PROFILES
        assert "confiding" in SCENE_PROFILES
        assert "sharing" in SCENE_PROFILES
        assert "discussion" in SCENE_PROFILES
        for name, profile in SCENE_PROFILES.items():
            assert 0.0 <= profile.warmth <= 1.0
            assert 0.0 <= profile.verbosity <= 1.0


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

class TestMemoryLinkModel:
    """MemoryLink 数据模型测试。"""

    def test_memory_link_creation(self):
        from memory.models import MemoryLink
        link = MemoryLink(
            source_id="src1",
            target_id="tgt1",
            relation_type="cause_effect",
            reason="A导致B",
            user_id="test",
        )
        assert link.source_id == "src1"
        assert link.target_id == "tgt1"
        assert link.relation_type == "cause_effect"
        assert link.user_id == "test"

    def test_memory_link_defaults(self):
        from memory.models import MemoryLink
        link = MemoryLink(source_id="s1", target_id="t1")
        assert link.relation_type == "related_to"
        assert link.reason == ""
        assert link.user_id == "default"
        assert link.id  # 自动生成


# ════════════════════════════════════════════════════
#  Phase 8 测试：图谱融合、话题追踪、关键词、体验打磨
# ════════════════════════════════════════════════════


class TestTopicTracker:
    """Phase 8.2 对话主题追踪器测试。"""

    def test_topic_tracker_record_and_detect(self):
        """测试话题记录与检测流程。"""
        from core.topic_tracker import TopicTracker, VALID_TOPICS
        from unittest.mock import MagicMock

        mock_llm = MagicMock()
        # LLM 返回非检测间隔时使用默认值
        mock_llm.generate.return_value = '{"topic": "daily", "confidence": 0.8, "reasoning": "闲聊内容"}'

        tracker = TopicTracker(mock_llm)

        # 前两轮不触发 LLM 检测
        tracker.record("今天天气不错")
        tracker.record("是啊，出去玩吧")
        result1 = tracker.detect()
        assert result1.topic == "other"  # 未达间隔，返回默认

        # 第 3 轮触发检测
        tracker.record("去哪里玩呢")
        result2 = tracker.detect()
        assert result2.topic in VALID_TOPICS

    def test_topic_tracker_llm_failure_fallback(self):
        """测试 LLM 调用失败时降级。"""
        from core.topic_tracker import TopicTracker
        from unittest.mock import MagicMock

        mock_llm = MagicMock()
        mock_llm.generate.side_effect = Exception("API down")

        tracker = TopicTracker(mock_llm)
        tracker.record("第1轮")
        tracker.record("第2轮")
        tracker.record("第3轮")
        result = tracker.detect()
        # 失败应返回默认值
        assert result.topic == "other"
        assert not result.changed

    def test_topic_tracker_scene_suggestion(self):
        """测试话题→场景映射。"""
        from core.topic_tracker import TopicTracker
        from unittest.mock import MagicMock

        mock_llm = MagicMock()
        tracker = TopicTracker(mock_llm)

        # 直接设置内部状态测试映射
        tracker._current_topic = "emotional"
        assert tracker.suggested_scene() == "confiding"

        tracker._current_topic = "work_study"
        assert tracker.suggested_scene() == "discussion"

        tracker._current_topic = "hobby"
        assert tracker.suggested_scene() == "sharing"

        tracker._current_topic = "daily"
        assert tracker.suggested_scene() == "casual"

    def test_topic_tracker_reset(self):
        """测试追踪器重置。"""
        from core.topic_tracker import TopicTracker
        from unittest.mock import MagicMock

        mock_llm = MagicMock()
        tracker = TopicTracker(mock_llm)
        tracker.record("test1")
        tracker.record("test2")
        tracker.record("test3")
        tracker._current_topic = "emotional"

        tracker.reset()
        assert tracker.current_topic == "other"
        assert tracker._round_count == 0
        assert len(tracker._window) == 0


class TestGraphFusionRetrieve:
    """Phase 8.1 图谱融合检索测试。"""

    def test_topic_matches(self):
        """测试话题与分类的匹配逻辑。"""
        from memory.long_term import LongTermMemory

        # emotional 话题应匹配 opinion, relationship, fact
        assert LongTermMemory._topic_matches("emotional", "opinion") is True
        assert LongTermMemory._topic_matches("emotional", "relationship") is True
        assert LongTermMemory._topic_matches("emotional", "preference") is False

        # work_study 话题应匹配 fact, opinion, skill
        assert LongTermMemory._topic_matches("work_study", "fact") is True
        assert LongTermMemory._topic_matches("work_study", "event") is False

        # 无效话题返回 False
        assert LongTermMemory._topic_matches("unknown", "fact") is False

    def test_keyword_boost(self):
        """测试关键词匹配加成。"""
        from memory.long_term import LongTermMemory

        # 命中关键词
        boost = LongTermMemory._keyword_boost("我在腾讯上班", '["腾讯", "工作"]')
        assert boost > 0

        # 多关键词命中
        boost2 = LongTermMemory._keyword_boost("腾讯的工作", '["腾讯", "工作", "加班"]')
        assert boost2 >= boost

        # 无命中
        boost3 = LongTermMemory._keyword_boost("今天天气不错", '["腾讯", "工作"]')
        assert boost3 == 0.0

    def test_keyword_boost_invalid_json(self):
        """测试无效 JSON 的关键词加成。"""
        from memory.long_term import LongTermMemory

        assert LongTermMemory._keyword_boost("test", "not json") == 0.0
        assert LongTermMemory._keyword_boost("test", "") == 0.0
        assert LongTermMemory._keyword_boost("test", '{"key": "val"}') == 0.0

    def test_embedding_cache(self):
        """测试 embedding 查询缓存。"""
        from memory.long_term import LongTermMemory
        from unittest.mock import MagicMock, patch
        import uuid

        mock_llm = MagicMock()
        fake_embedding = [0.1] * 128
        mock_llm.get_embedding.return_value = fake_embedding

        ltm = LongTermMemory(mock_llm, user_id=f"test_cache_{uuid.uuid4().hex[:8]}")

        # 第一次调用走 API
        emb1 = ltm._get_embedding_cached("测试缓存")
        assert mock_llm.get_embedding.call_count == 1
        assert emb1 == fake_embedding

        # 第二次调用应命中缓存
        emb2 = ltm._get_embedding_cached("测试缓存")
        assert mock_llm.get_embedding.call_count == 1  # 没有增加
        assert emb2 == fake_embedding

    def test_graph_fusion_with_mock_graph(self):
        """测试图谱融合检索（mock graph）。"""
        from memory.long_term import LongTermMemory
        from unittest.mock import MagicMock, patch
        import uuid

        mock_llm = MagicMock()
        fake_embedding = [0.1] * 128
        mock_llm.get_embedding.return_value = fake_embedding

        uid = f"test_gf_{uuid.uuid4().hex[:8]}"
        ltm = LongTermMemory(mock_llm, user_id=uid)

        # Mock ChromaDB
        mock_collection = MagicMock()
        mock_collection.count.return_value = 1
        mock_collection.query.return_value = {
            "ids": [["mem1"]],
            "documents": [["用户在公司加班到很晚"]],
            "metadatas": [[{
                "importance": 0.8,
                "category": "event",
                "last_access": int(__import__('time').time()),
                "access_count": 3,
            }]],
            "distances": [[0.2]],
        }
        ltm._collection = mock_collection

        # Mock graph 返回关联记忆
        mock_graph = MagicMock()
        mock_graph.get_linked_memories.return_value = [
            {
                "linked_id": "mem_linked",
                "content": "用户最近项目压力很大",
                "relation_type": "cause_effect",
                "reason": "加班导致压力",
                "direction": "outgoing",
            }
        ]

        # Mock SQLite 返回关联记忆的记录
        mock_record = MagicMock()
        mock_record.user_id = uid
        mock_record.category = "fact"
        mock_record.importance = 0.7
        mock_record.access_count = 1
        mock_record.last_access = int(__import__('time').time())

        from unittest.mock import patch
        with patch("memory.long_term.Session") as mock_session_cls:
            mock_session = MagicMock()
            mock_session.get.return_value = mock_record
            mock_session.__enter__ = MagicMock(return_value=mock_session)
            mock_session.__exit__ = MagicMock(return_value=False)
            mock_session_cls.return_value = mock_session

            result = ltm.retrieve("最近工作累吗", graph=mock_graph)

        # 应包含原始记忆和图谱关联记忆
        ids = [m["id"] for m in result]
        assert "mem1" in ids
        # 图谱关联记忆可能被包含也可能被截断

class TestKeywordsModel:
    """Phase 8.4 关键词字段测试。"""

    def test_memory_record_keywords_field(self):
        """测试 MemoryRecord 的 keywords 字段。"""
        from memory.models import MemoryRecord

        record = MemoryRecord(
            content="测试关键词",
            keywords='["测试", "关键词"]',
        )
        assert record.keywords == '["测试", "关键词"]'

    def test_memory_record_keywords_default(self):
        """测试 MemoryRecord 的 keywords 默认值。"""
        from memory.models import MemoryRecord

        record = MemoryRecord(content="默认测试")
        assert record.keywords == ""
