"""主动消息 API 集成测试。"""

from __future__ import annotations

import asyncio


def test_proactive_status_and_send_and_config_endpoints(monkeypatch):
    from fastapi.testclient import TestClient
    import api

    class _FakeManager:
        def __init__(self) -> None:
            self.status_calls: list[str] = []
            self.run_once_calls: list[tuple[str, str, bool]] = []
            self.updated = False

        def status(self, user_id: str) -> dict:
            self.status_calls.append(user_id)
            return {
                "enabled": True,
                "started": True,
                "quiet_hours": {"start": 23, "end": 7},
                "last_sent": {"id": "x1"},
                "pending": 1,
                "daily_usage": {"llm_count": 1, "template_count": 2, "token_used": 100, "daily_llm_limit": 5, "remaining_llm": 4},
                "monthly_usage": {"month": "2026-04", "days": 1, "llm_count": 1, "template_count": 2, "token_used": 100},
            }

        async def run_once(self, user_id: str, trigger_type: str = "manual", dry_run: bool = False) -> dict:
            self.run_once_calls.append((user_id, trigger_type, dry_run))
            return {
                "sent": False,
                "dry_run": dry_run,
                "would_send": True,
                "message_type": "greeting",
                "content": "早安",
                "llm_used": False,
                "token_used": 18,
                "dedupe_key": "greeting:2026-04-27",
                "trigger_type": trigger_type,
            }

        def update_runtime_config(self, ensure_started: bool = False) -> None:
            self.updated = True

        def stop(self) -> None:
            return None

    monkeypatch.setattr(api.settings, "api_access_token", "")

    with TestClient(api.app) as client:
        fake_manager = _FakeManager()
        monkeypatch.setattr(api, "_proactive_manager", fake_manager)

        status_resp = client.post("/api/proactive/status", json={"user_id": "u1"})
        assert status_resp.status_code == 200
        assert status_resp.json()["daily_usage"]["llm_count"] == 1

        send_resp = client.post(
            "/api/proactive/send",
            json={"user_id": "u1", "trigger_type": "greeting", "dry_run": True},
        )
        assert send_resp.status_code == 200
        assert send_resp.json()["dry_run"] is True
        assert send_resp.json()["would_send"] is True
        assert fake_manager.run_once_calls[-1] == ("u1", "greeting", True)

        config_resp = client.post(
            "/api/proactive/config",
            json={
                "daily_llm_limit": 7,
                "cooldown_minutes": 45,
                "weather_location": "Shanghai",
                "greeting_cron": "*/10 * * * *",
            },
        )
        assert config_resp.status_code == 200
        assert config_resp.json()["daily_llm_limit"] == 7
        assert config_resp.json()["weather_location"] == "Shanghai"
        assert fake_manager.updated is True


def test_proactive_events_endpoint_streams_data(monkeypatch):
    import api

    class _FakeQueueBroker:
        def __init__(self) -> None:
            self.subscribed: list[str] = []
            self.unsubscribed: list[str] = []

        async def subscribe(self, user_id: str):
            self.subscribed.append(user_id)
            queue: asyncio.Queue[str] = asyncio.Queue()
            await queue.put('{"type":"proactive","message":"hello"}')
            return queue

        async def unsubscribe(self, user_id: str, queue):
            self.unsubscribed.append(user_id)

    class _FakeRequest:
        def __init__(self) -> None:
            self._calls = 0

        async def is_disconnected(self) -> bool:
            self._calls += 1
            return self._calls > 1

    async def _run():
        broker = _FakeQueueBroker()
        monkeypatch.setattr(api, "_sse_broker", broker)
        response = await api.proactive_events(_FakeRequest(), user_id="u2")
        chunks: list[str] = []
        async for chunk in response.body_iterator:
            if isinstance(chunk, bytes):
                chunk = chunk.decode("utf-8")
            chunks.append(chunk)
        return response, chunks, broker

    response, chunks, broker = asyncio.run(_run())

    assert response.media_type == "text/event-stream"
    assert broker.subscribed == ["u2"]
    assert broker.unsubscribed == ["u2"]
    assert any("hello" in chunk for chunk in chunks)


def test_websocket_send_helpers_serialize_access():
    import api

    class _FakeWebSocket:
        def __init__(self) -> None:
            self.events: list[tuple[str, object]] = []
            self.active = 0

        async def send_json(self, payload):
            assert self.active == 0
            self.active += 1
            await asyncio.sleep(0.01)
            self.events.append(("json", payload))
            self.active -= 1

        async def send_text(self, payload):
            assert self.active == 0
            self.active += 1
            await asyncio.sleep(0.01)
            self.events.append(("text", payload))
            self.active -= 1

    async def _run():
        websocket = _FakeWebSocket()
        send_lock = asyncio.Lock()
        await asyncio.gather(
            api._websocket_send_json(websocket, send_lock, {"type": "chunk", "content": "a"}),
            api._websocket_send_text(websocket, send_lock, '{"type":"proactive"}'),
        )
        return websocket.events

    events = asyncio.run(_run())
    assert len(events) == 2
    assert {kind for kind, _ in events} == {"json", "text"}


def test_proactive_queue_and_retry_endpoints(monkeypatch):
    from fastapi.testclient import TestClient
    import api

    class _FakeManager:
        def queue(self, user_id: str, limit: int = 20) -> list[dict]:
            return [
                {
                    "id": "msg-1",
                    "user_id": user_id,
                    "message_type": "greeting",
                    "content": "早安",
                    "dedupe_key": "greeting:2026-04-27",
                    "retry_count": 1,
                    "next_retry_at": 0,
                    "last_error": "",
                    "created_at": 123,
                }
            ][:limit]

        async def retry_message(self, message_id: str) -> dict:
            return {"ok": True, "message_id": message_id, "channel": "console"}

        def stop(self) -> None:
            return None

    monkeypatch.setattr(api.settings, "api_access_token", "")

    with TestClient(api.app) as client:
        monkeypatch.setattr(api, "_proactive_manager", _FakeManager())

        queue_resp = client.post("/api/proactive/queue", json={"user_id": "u9", "limit": 5})
        assert queue_resp.status_code == 200
        assert queue_resp.json()[0]["id"] == "msg-1"

        retry_resp = client.post("/api/proactive/retry", json={"message_id": "msg-1"})
        assert retry_resp.status_code == 200
        assert retry_resp.json()["ok"] is True
        assert retry_resp.json()["channel"] == "console"
