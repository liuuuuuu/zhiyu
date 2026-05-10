# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
