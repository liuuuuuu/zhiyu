"""Web UI tests."""

from __future__ import annotations

import asyncio


def test_web_app_exposes_proactive_tab():
    import web
    from gradio.layouts.tabs import Tabs

    tab_labels: list[str | None] = []
    for child in web.app.children:
        if isinstance(child, Tabs):
            tab_labels.extend(getattr(tab, "label", None) for tab in child.children)

    assert "⏰ 主动" in tab_labels


def test_proactive_dashboard_helpers_render(monkeypatch):
    import web

    class _FakeManager:
        def status(self, user_id: str) -> dict:
            assert user_id == "default"
            return {
                "enabled": True,
                "started": True,
                "quiet_hours": {"start": 23, "end": 7},
                "last_sent": {
                    "message_type": "greeting",
                    "sent_at": 1710000000,
                    "channel": "console",
                    "content": "早安",
                },
                "pending": 2,
                "daily_usage": {
                    "llm_count": 1,
                    "daily_llm_limit": 5,
                    "template_count": 3,
                    "token_used": 88,
                },
                "monthly_usage": {"llm_count": 4, "template_count": 7, "token_used": 420},
            }

        def queue(self, user_id: str, limit: int = 20) -> list[dict]:
            assert user_id == "default"
            assert limit == 20
            return [
                {
                    "id": "msg-1",
                    "message_type": "greeting",
                    "content": "早安，今天也要加油",
                    "retry_count": 1,
                    "next_retry_at": 1710000600,
                    "last_error": "",
                }
            ]

        async def run_once(self, user_id: str, trigger_type: str = "manual", dry_run: bool = False) -> dict:
            assert user_id == "default"
            return {
                "dry_run": dry_run,
                "sent": not dry_run,
                "would_send": True,
                "message_type": trigger_type,
                "content": "早安",
                "llm_used": False,
                "token_used": 12,
                "trigger_type": trigger_type,
                "reason": "ok",
            }

        def update_runtime_config(self) -> None:
            return None

    monkeypatch.setattr(web, "_proactive_manager", _FakeManager())
    monkeypatch.setattr(web, "_proactive_inbox", [
        {
            "time": "05-07 08:00:00",
            "user_id": "default",
            "channel": "console",
            "trigger_type": "greeting",
            "content": "早安",
        }
    ])

    status = web.proactive_status()
    queue = web.proactive_queue()
    inbox = web.proactive_inbox()

    assert "主动消息状态" in status
    assert "今日 LLM 用量" in status
    assert "待发送队列" in queue
    assert "早安" in queue
    assert "收件箱" in inbox
    assert "greeting" in inbox


def test_proactive_send_and_config_updates(monkeypatch):
    import web

    class _FakeManager:
        def __init__(self) -> None:
            self.updated = False
            self.calls: list[tuple[str, str, bool]] = []

        async def run_once(self, user_id: str, trigger_type: str = "manual", dry_run: bool = False) -> dict:
            self.calls.append((user_id, trigger_type, dry_run))
            return {
                "dry_run": dry_run,
                "sent": not dry_run,
                "would_send": True,
                "message_type": trigger_type,
                "content": "新的一天开始了",
                "llm_used": True,
                "token_used": 17,
                "trigger_type": trigger_type,
                "reason": "ok",
            }

        def status(self, user_id: str) -> dict:
            return {
                "enabled": True,
                "started": True,
                "quiet_hours": {"start": 23, "end": 7},
                "last_sent": None,
                "pending": 0,
                "daily_usage": {"llm_count": 0, "daily_llm_limit": 5, "template_count": 0, "token_used": 0},
                "monthly_usage": {"llm_count": 0, "template_count": 0, "token_used": 0},
            }

        def queue(self, user_id: str, limit: int = 20) -> list[dict]:
            return []

        def update_runtime_config(self, ensure_started: bool = False) -> None:
            self.updated = ensure_started

    fake_manager = _FakeManager()
    monkeypatch.setattr(web, "_proactive_manager", fake_manager)
    monkeypatch.setattr(web.settings, "proactive_enabled", True)
    monkeypatch.setattr(web.settings, "proactive_daily_llm_limit", 5)
    monkeypatch.setattr(web.settings, "proactive_message_cooldown_minutes", 60)
    monkeypatch.setattr(web.settings, "proactive_quiet_hours_start", 23)
    monkeypatch.setattr(web.settings, "proactive_quiet_hours_end", 7)
    monkeypatch.setattr(web.settings, "proactive_weather_location", "Beijing")
    monkeypatch.setattr(web, "_proactive_inbox", [])

    summary, status, queue, inbox = asyncio.run(web.proactive_send(trigger_type="greeting", dry_run=True))
    assert "主动消息预览" in summary
    assert "greeting" in summary
    assert "主动消息状态" in status
    assert "待发送队列" in queue
    assert "收件箱" in inbox
    assert fake_manager.calls[-1] == ("default", "greeting", True)

    config_summary, status, queue, inbox = web.proactive_config(
        enabled=False,
        daily_llm_limit=7,
        cooldown_minutes=45,
        quiet_hours_start=22,
        quiet_hours_end=8,
        weather_location="Shanghai",
    )
    assert "配置已更新" in config_summary
    assert "关闭" in config_summary
    assert web.settings.proactive_enabled is False
    assert web.settings.proactive_daily_llm_limit == 7
    assert web.settings.proactive_message_cooldown_minutes == 45
    assert web.settings.proactive_quiet_hours_start == 22
    assert web.settings.proactive_quiet_hours_end == 8
    assert web.settings.proactive_weather_location == "Shanghai"
    assert fake_manager.updated is True
    assert "主动消息状态" in status
    assert "待发送队列" in queue
    assert "收件箱" in inbox


def test_web_proactive_load_starts_manager(monkeypatch):
    import web

    class _FakeManager:
        def __init__(self) -> None:
            self.started = 0

        def start(self) -> None:
            self.started += 1

    fake_manager = _FakeManager()
    monkeypatch.setattr(web, "_proactive_manager", fake_manager)

    web._ensure_proactive_started()

    assert fake_manager.started == 1