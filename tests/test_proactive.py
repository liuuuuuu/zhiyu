"""主动消息模块测试。"""

import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlmodel import Session


def test_message_queue_dedupe_and_cooldown(tmp_path):
    from core.proactive.message_queue import ProactiveMessageQueue
    from memory.models import ProactiveMessage, get_engine

    db_path = str(tmp_path / "proactive.db")
    queue = ProactiveMessageQueue(db_path)

    first = queue.enqueue_if_allowed(
        user_id="u1",
        message_type="morning",
        content="早安",
        dedupe_key="morning:2026-04-27",
        cooldown_minutes=60,
    )
    assert first is not None

    duplicate_key = queue.enqueue_if_allowed(
        user_id="u1",
        message_type="morning",
        content="早安2",
        dedupe_key="morning:2026-04-27",
        cooldown_minutes=60,
    )
    assert duplicate_key is None

    queue.mark_sent(first.id, "test")

    blocked_by_cooldown = queue.enqueue_if_allowed(
        user_id="u1",
        message_type="morning",
        content="早安3",
        dedupe_key="morning:2026-04-28",
        cooldown_minutes=60,
    )
    assert blocked_by_cooldown is None

    # 手动回拨发送时间，验证冷却后可再次入队
    engine = get_engine(db_path)
    with Session(engine) as session:
        row = session.get(ProactiveMessage, first.id)
        row.sent_at = int(time.time()) - 7200
        session.add(row)
        session.commit()

    allowed = queue.enqueue_if_allowed(
        user_id="u1",
        message_type="morning",
        content="早安4",
        dedupe_key="morning:2026-04-29",
        cooldown_minutes=60,
    )
    assert allowed is not None


def test_user_registry_bootstrap_and_registration(tmp_path):
    from memory.conversation import Conversation, ConversationStore, Message
    from memory.models import bootstrap_user_registry, get_engine, list_registered_user_ids

    db_path = str(tmp_path / "users.db")
    engine = get_engine(db_path)

    # 旧数据里已有用户，但没有显式的用户索引记录
    with Session(engine) as session:
        session.add(Conversation(id="legacy-conv", user_id="legacy_user", title="旧会话"))
        session.add(
            Message(
                user_id="legacy_user",
                conversation_id="legacy-conv",
                role="user",
                content="hello",
            )
        )
        session.commit()

    registered = bootstrap_user_registry(db_path)
    assert "legacy_user" in registered

    store = ConversationStore(db_path, user_id="fresh_user")
    store.create_conversation("新会话")

    registered = list_registered_user_ids(db_path)
    assert "fresh_user" in registered


def test_cost_controller_strategy_and_record(tmp_path):
    from core.proactive.cost_control import CostController

    db_path = str(tmp_path / "cost.db")
    cost = CostController(db_path, daily_llm_limit=2)

    # 低亲密度永不走 LLM
    assert cost.decide_llm("u1", intimacy=0.2) is False

    # 高亲密度可走 LLM（在限额内）
    assert cost.decide_llm("u1", intimacy=0.9) is True
    cost.record("u1", llm_used=True, token_used=100)
    cost.record("u1", llm_used=True, token_used=120)

    # 达到限额后应被拦截
    assert cost.decide_llm("u1", intimacy=0.9) is False

    status = cost.get_status("u1")
    assert status["llm_count"] == 2
    assert status["token_used"] == 220


def test_sse_broker_publish_and_subscribe():
    import asyncio

    from core.channels.sse_channel import SSEBroker

    async def _run():
        broker = SSEBroker()
        queue = await broker.subscribe("u1")
        sent = await broker.publish("u1", {"type": "proactive", "message": "hi"})
        assert sent == 1

        payload = await asyncio.wait_for(queue.get(), timeout=1)
        assert "proactive" in payload
        assert "hi" in payload

        await broker.unsubscribe("u1", queue)

    asyncio.run(_run())


def test_webhook_channel_posts_json_payload(monkeypatch):
    import asyncio

    from core.channels.webhook_channel import WebhookChannel

    captured = {}

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b"ok"

    def _fake_urlopen(request, timeout=0):
        captured["url"] = request.full_url
        captured["body"] = request.data.decode("utf-8")
        captured["timeout"] = timeout
        return _FakeResponse()

    monkeypatch.setattr("core.channels.webhook_channel.urlopen", _fake_urlopen)

    async def _run():
        channel = WebhookChannel("https://example.com/hook", timeout_seconds=5)
        await channel.send("u1", "hello webhook")

    asyncio.run(_run())

    assert captured["url"] == "https://example.com/hook"
    assert "hello webhook" in captured["body"]
    assert '"user_id": "u1"' in captured["body"]
    assert captured["timeout"] == 5


def test_manager_select_message_routing_priority():
    from core.proactive.manager import ProactiveManager

    class _FakeTrigger:
        def __init__(self, payload):
            self.payload = payload

        def check(self, messenger):
            return self.payload

    mgr = ProactiveManager(channels=[], engine_getter=lambda _: None, user_ids_provider=lambda: [])
    mgr._triggers = {
        "stale": _FakeTrigger(None),
        "emotion": _FakeTrigger({"type": "emotion_care", "content": "care"}),
        "greeting": _FakeTrigger({"type": "morning", "content": "hi"}),
    }
    mgr._trigger_order = ["stale", "emotion", "greeting"]

    class _FakeMessenger:
        def check_and_generate(self):
            return {"type": "fallback", "content": "fallback"}

    msg = mgr._select_message(_FakeMessenger(), "manual")
    assert msg is not None
    assert msg["type"] == "emotion_care"


def test_manager_select_message_specific_trigger():
    from core.proactive.manager import ProactiveManager

    class _FakeTrigger:
        def __init__(self, payload):
            self.payload = payload

        def check(self, messenger):
            return self.payload

    mgr = ProactiveManager(channels=[], engine_getter=lambda _: None, user_ids_provider=lambda: [])
    mgr._triggers = {
        "greeting": _FakeTrigger({"type": "morning", "content": "hello"}),
    }

    class _FakeMessenger:
        def check_and_generate(self):
            return {"type": "fallback", "content": "fallback"}

    msg = mgr._select_message(_FakeMessenger(), "greeting")
    assert msg is not None
    assert msg["type"] == "morning"


def test_milestone_trigger_uses_messenger_check():
    from core.proactive.triggers.milestone import MilestoneTrigger

    class _FakeMessenger:
        class _Profile:
            total_interactions = 120

        _personality = type("P", (), {"profile": _Profile()})()

        def _check_milestone(self, profile):
            return {"type": "milestone", "content": f"{profile.total_interactions}"}

    msg = MilestoneTrigger().check(_FakeMessenger())
    assert msg is not None
    assert msg["type"] == "milestone"


def test_random_recall_trigger_template_mode(monkeypatch):
    from core.proactive.triggers.random_recall import RandomRecallTrigger

    class _FakeLTM:
        def get_dormant_memories(self, **kwargs):
            return [{"id": "m1", "content": "你以前说过喜欢猫", "category": "preference", "importance": 0.8}]

    class _FakeMessenger:
        _ltm = _FakeLTM()
        _llm = None

    monkeypatch.setattr("core.proactive.triggers.random_recall.random.choice", lambda seq: seq[0])
    msg = RandomRecallTrigger().check(_FakeMessenger())
    assert msg is not None
    assert msg["type"] == "random_recall"
    assert "记得" in msg["content"] or "之前" in msg["content"]


def test_memory_anniversary_trigger_uses_messenger_check():
    from core.proactive.triggers.memory_anniversary import MemoryAnniversaryTrigger

    class _FakeMessenger:
        def _check_memory_anniversary(self, now):
            return {"type": "anniversary", "content": "周年纪念"}

    msg = MemoryAnniversaryTrigger().check(_FakeMessenger())
    assert msg is not None
    assert msg["type"] == "anniversary"


def test_info_share_trigger_combines_weather_and_calendar(monkeypatch):
    from core.proactive.triggers.info_share import InfoShareTrigger
    from datetime import datetime

    today = datetime.now().strftime("%Y-%m-%d")

    class _FakeLTM:
        def list_all(self, category=None):
            return [{"content": f"{today} 要开会"}, {"content": "别忘了今天交报告"}]

    class _FakeMessenger:
        _ltm = _FakeLTM()

    trigger = InfoShareTrigger(weather_location="Shanghai")
    monkeypatch.setattr(trigger, "_fetch_weather", lambda: "上海今天晴，气温25℃")

    msg = trigger.check(_FakeMessenger())
    assert msg is not None
    assert msg["type"] == "info_share"
    assert "上海今天晴" in msg["content"]
    assert "今天的记忆提醒" in msg["content"]


def test_message_queue_can_enqueue_reason(tmp_path):
    from core.proactive.message_queue import ProactiveMessageQueue

    db_path = str(tmp_path / "can-enqueue.db")
    queue = ProactiveMessageQueue(db_path)

    allowed, reason = queue.can_enqueue(
        user_id="u2",
        message_type="stale_reminder",
        dedupe_key="stale:2026-04-27",
        cooldown_minutes=60,
    )
    assert allowed is True
    assert reason == "ok"


def test_message_queue_list_pending_respects_retry_time(tmp_path):
    from core.proactive.message_queue import ProactiveMessageQueue
    from memory.models import ProactiveMessage, get_engine
    from sqlmodel import Session

    db_path = str(tmp_path / "pending.db")
    queue = ProactiveMessageQueue(db_path)

    row = queue.enqueue_if_allowed(
        user_id="u3",
        message_type="greeting",
        content="早安",
        dedupe_key="greeting:2026-04-27",
        cooldown_minutes=60,
    )
    assert row is not None

    engine = get_engine(db_path)
    with Session(engine) as session:
        stored = session.get(ProactiveMessage, row.id)
        stored.next_retry_at = int(time.time()) + 3600
        session.add(stored)
        session.commit()

    assert queue.list_pending(limit=10) == []

    with Session(engine) as session:
        stored = session.get(ProactiveMessage, row.id)
        stored.next_retry_at = 0
        session.add(stored)
        session.commit()

    pending = queue.list_pending(limit=10)
    assert len(pending) == 1
    assert pending[0].id == row.id


def test_manager_run_once_dry_run(monkeypatch):
    import asyncio

    from core.proactive.manager import ProactiveManager

    class _FakeEngine:
        class _Profile:
            intimacy = 0.8

        _personality = type("P", (), {"profile": _Profile()})()

    mgr = ProactiveManager(channels=[], engine_getter=lambda _uid: _FakeEngine(), user_ids_provider=lambda: [])

    class _FakeMessenger:
        pass

    monkeypatch.setattr(mgr, "_get_messenger", lambda user_id, engine, allow_llm: _FakeMessenger())
    monkeypatch.setattr(
        mgr,
        "_select_message",
        lambda messenger, trigger_type: {"type": "greeting", "content": "hello"},
    )
    monkeypatch.setattr(mgr._cost, "decide_llm", lambda user_id, intimacy: True)
    monkeypatch.setattr(mgr._queue, "can_enqueue", lambda **kwargs: (True, "ok"))

    result = asyncio.run(mgr.run_once("u1", trigger_type="greeting", dry_run=True))
    assert result["dry_run"] is True
    assert result["would_send"] is True
    assert result["sent"] is False
    assert result["message_type"] == "greeting"


def test_manager_broadcasts_to_all_delivery_channels(monkeypatch):
    import asyncio

    from core.proactive.manager import ProactiveManager

    class _FakeEngine:
        class _Profile:
            intimacy = 0.8

        _personality = type("P", (), {"profile": _Profile()})()

        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def record_proactive_message(self, content: str, msg_type: str = "proactive") -> None:
            self.calls.append((msg_type, content))

    class _FakeChannel:
        def __init__(self, name: str, delivered: int) -> None:
            self.name = name
            self.delivered = delivered
            self.calls: list[tuple[str, str]] = []

        async def send(self, user_id: str, message: str) -> int:
            self.calls.append((user_id, message))
            return self.delivered

    fake_engine = _FakeEngine()
    channels = [
        _FakeChannel("sse", 0),
        _FakeChannel("console", 1),
        _FakeChannel("websocket", 1),
    ]
    mgr = ProactiveManager(channels=channels, engine_getter=lambda _uid: fake_engine, user_ids_provider=lambda: [])

    class _FakeMessenger:
        pass

    monkeypatch.setattr(mgr, "_get_messenger", lambda user_id, engine, allow_llm: _FakeMessenger())
    monkeypatch.setattr(mgr, "_select_message", lambda messenger, trigger_type: {"type": "greeting", "content": "hello"})
    monkeypatch.setattr(mgr, "_is_quiet_hour", lambda: False)
    monkeypatch.setattr(mgr._cost, "decide_llm", lambda user_id, intimacy: False)
    monkeypatch.setattr(mgr._cost, "record", lambda **kwargs: None)
    monkeypatch.setattr(mgr._queue, "enqueue_if_allowed", lambda **kwargs: type("Row", (), {"id": "msg-1"})())

    marks: dict[str, tuple] = {}
    monkeypatch.setattr(mgr._queue, "mark_sent", lambda msg_id, channel: marks.setdefault("sent", (msg_id, channel)))
    monkeypatch.setattr(
        mgr._queue,
        "mark_retry",
        lambda msg_id, error, base_delay_seconds=2: marks.setdefault("retry", (msg_id, error, base_delay_seconds)),
    )

    result = asyncio.run(mgr._check_user("u1", trigger_type="greeting", dry_run=False))

    assert result["sent"] is True
    assert channels[0].calls == [("u1", "hello")]
    assert channels[1].calls == [("u1", "hello")]
    assert channels[2].calls == [("u1", "hello")]
    assert marks["sent"] == ("msg-1", "console,websocket")
    assert "retry" not in marks


def test_manager_update_runtime_config_can_restart(monkeypatch):
    from core.proactive.manager import ProactiveManager

    mgr = ProactiveManager(channels=[], engine_getter=lambda _: None, user_ids_provider=lambda: [])

    start_calls: list[str] = []
    stop_calls: list[str] = []

    def _fake_start() -> None:
        start_calls.append("start")
        mgr._started = True

    def _fake_stop() -> None:
        stop_calls.append("stop")
        mgr._started = False

    monkeypatch.setattr(mgr, "start", _fake_start)
    monkeypatch.setattr(mgr, "stop", _fake_stop)

    monkeypatch.setattr("core.proactive.manager.settings.proactive_enabled", False)
    mgr._started = True
    mgr.update_runtime_config(ensure_started=True)
    assert stop_calls == ["stop"]
    assert start_calls == []
    assert mgr._started is False

    monkeypatch.setattr("core.proactive.manager.settings.proactive_enabled", True)
    mgr.update_runtime_config(ensure_started=True)
    assert start_calls == ["start"]
    assert mgr._started is True


def test_manager_recover_pending_resends_message(monkeypatch, tmp_path):
    import asyncio

    from core.proactive.manager import ProactiveManager
    from core.proactive.message_queue import ProactiveMessageQueue
    from memory.models import ProactiveMessage, get_engine
    from sqlmodel import Session

    db_path = str(tmp_path / "recover.db")
    monkeypatch.setattr("core.proactive.manager.get_runtime_db_path", lambda: db_path)

    class _FakeEngine:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def record_proactive_message(self, content: str, msg_type: str = "proactive") -> None:
            self.calls.append((msg_type, content))

    fake_engine = _FakeEngine()

    class _FakeChannel:
        name = "console"

        def __init__(self) -> None:
            self.sent: list[str] = []

        async def send(self, user_id: str, message: str) -> None:
            self.sent.append(f"{user_id}:{message}")

    channel = _FakeChannel()
    mgr = ProactiveManager(channels=[channel], engine_getter=lambda _: fake_engine, user_ids_provider=lambda: [])
    mgr._started = False

    queue = ProactiveMessageQueue(db_path)
    row = queue.enqueue_if_allowed(
        user_id="u4",
        message_type="greeting",
        content="早安恢复",
        dedupe_key="greeting:2026-04-27-recover",
        cooldown_minutes=60,
    )
    assert row is not None

    with Session(get_engine(db_path)) as session:
        stored = session.get(ProactiveMessage, row.id)
        stored.next_retry_at = 0
        session.add(stored)
        session.commit()

    monkeypatch.setattr(mgr, "_queue", queue)
    asyncio.run(mgr._recover_pending())

    with Session(get_engine(db_path)) as session:
        stored = session.get(ProactiveMessage, row.id)
        assert stored.status == "sent"
        assert stored.sent_at > 0

    assert channel.sent == ["u4:早安恢复"]
    assert fake_engine.calls == [("greeting", "早安恢复")]
