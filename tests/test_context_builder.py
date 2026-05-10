# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestContextBuilder:
    """ContextBuilder 单元测试。"""

    def test_build_messages_structure(self):
        from memory.short_term import ShortTermMemory
        from core.context_builder import ContextBuilder

        st = ShortTermMemory()
        st.add_turn("你好", "嗨！")
        st.add_turn("我叫小明", "你好小明！")

        cb = ContextBuilder(st)
        ctx = cb.build("今天天气怎么样", [])

        # 验证 messages 结构
        assert len(ctx.messages) >= 3  # system + 至少2轮历史 + 当前输入
        assert ctx.messages[0]["role"] == "system"
        assert ctx.messages[-1]["role"] == "user"
        assert ctx.messages[-1]["content"] == "今天天气怎么样"

    def test_build_with_retrieved_memories(self):
        from memory.short_term import ShortTermMemory
        from core.context_builder import ContextBuilder

        st = ShortTermMemory()
        cb = ContextBuilder(st)

        memories = [
            {"id": "test-1", "content": "用户名叫小明", "score": 0.9, "category": "identity"},
            {"id": "test-2", "content": "用户喜欢猫", "score": 0.7, "category": "preference"},
        ]
        ctx = cb.build("你记得我吗", memories)

        assert ctx.retrieved_memory_ids == ["test-1", "test-2"]
        # system prompt 应包含记忆片段
        system_content = ctx.messages[0]["content"]
        assert "用户名叫小明" in system_content
        assert "[身份]" in system_content

    def test_token_budget_truncation(self):
        from memory.short_term import ShortTermMemory
        from core.context_builder import ContextBuilder

        st = ShortTermMemory()
        # 添加大量对话历史
        for i in range(30):
            st.add_turn(f"这是第{i}轮的测试问题" * 50, f"这是第{i}轮的测试回答" * 50)

        cb = ContextBuilder(st)
        ctx = cb.build("你好", [])

        # 短期记忆应该被截断，不会包含所有 30 轮
        user_msgs = [m for m in ctx.messages if m["role"] == "user"]
        # system(1) + 当前输入(1) = 2 个非 assistant 消息
        # 剩下的 user 消息数应该远少于 30
        assert len(user_msgs) < 15


class TestMemoryJudge:
    """MemoryJudge 单元测试。"""

    def test_should_trigger_by_round_count(self):
        from core.memory_judge import MemoryJudge

        mock_llm = MagicMock()
        mock_lt = MagicMock()
        judge = MemoryJudge(mock_llm, mock_lt)

        # round_count % 5 == 0 时应触发
        assert judge.should_trigger("随便聊聊", 5) is True
        assert judge.should_trigger("随便聊聊", 10) is True

    def test_should_trigger_by_keyword(self):
        from core.memory_judge import MemoryJudge

        mock_llm = MagicMock()
        mock_lt = MagicMock()
        judge = MemoryJudge(mock_llm, mock_lt)

        # 包含关键词应触发
        assert judge.should_trigger("我叫小明", 1) is True
        assert judge.should_trigger("我喜欢猫", 2) is True

    def test_clean_json_response(self):
        from core.memory_judge import MemoryJudge

        # 带 Markdown 代码块
        assert MemoryJudge._clean_json_response('```json\n{"facts": []}\n```') == '{"facts": []}'
        assert MemoryJudge._clean_json_response('```\n{"facts": []}\n```') == '{"facts": []}'

        # 纯 JSON
        assert MemoryJudge._clean_json_response('{"facts": []}') == '{"facts": []}'

    def test_format_conversation(self):
        from core.memory_judge import MemoryJudge

        mock_llm = MagicMock()
        mock_lt = MagicMock()
        judge = MemoryJudge(mock_llm, mock_lt)

        turns = [
            {"question": "你好", "answer": "嗨！"},
            {"question": "我叫小明", "answer": "你好小明！"},
        ]
        text = judge._format_conversation(turns)
        assert "用户: 你好" in text
        assert "知屿: 嗨！" in text

    def test_normalize_keywords(self):
        from core.memory_judge import MemoryJudge

        assert MemoryJudge._normalize_keywords(["腾讯", "工作", "腾讯", " "]) == ["腾讯", "工作"]
        assert MemoryJudge._normalize_keywords("腾讯, 工作, 加班") == ["腾讯", "工作", "加班"]
        assert MemoryJudge._normalize_keywords("   ") == []
        assert MemoryJudge._normalize_keywords(None) == []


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
