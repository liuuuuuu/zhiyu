# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
