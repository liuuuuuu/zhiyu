"""后台主动消息管理器。"""

from __future__ import annotations

import asyncio
import logging
import random
from datetime import datetime
from typing import Callable

try:
    from apscheduler.schedulers.asyncio import AsyncIOScheduler
    from apscheduler.triggers.cron import CronTrigger
except ImportError:  # pragma: no cover - 用于未安装依赖时的兼容
    AsyncIOScheduler = None
    CronTrigger = None

from config import settings, get_runtime_db_path
from core.channels import BaseChannel
from core.identifiers import normalize_user_id
from core.scheduler import ProactiveMessenger
from .base_trigger import BaseTrigger
from .cost_control import CostController
from .message_queue import ProactiveMessageQueue
from .triggers import (
    CuriosityTrigger,
    EmotionCareTrigger,
    GreetingTrigger,
    InfoShareTrigger,
    MemoryAnniversaryTrigger,
    MilestoneTrigger,
    RandomRecallTrigger,
    StaleTrigger,
)

logger = logging.getLogger(__name__)


class _NoopScheduler:
    """未安装 APScheduler 时的占位调度器。"""

    def add_job(self, *args, **kwargs):
        return None

    def start(self):
        return None

    def shutdown(self, wait: bool = False):
        _ = wait
        return None


class ProactiveManager:
    """主动消息后台服务。

    负责周期检查、消息去重、成本闸门与多通道发送。
    """

    def __init__(
        self,
        channels: list[BaseChannel],
        engine_getter: Callable[[str], object],
        user_ids_provider: Callable[[], list[str]],
    ) -> None:
        self._channels = channels
        self._engine_getter = engine_getter
        self._user_ids_provider = user_ids_provider
        self._scheduler = self._create_scheduler()
        db_path = get_runtime_db_path()
        self._cost = CostController(db_path, settings.proactive_daily_llm_limit)
        self._queue = ProactiveMessageQueue(db_path)
        self._messengers: dict[str, ProactiveMessenger] = {}
        self._triggers: dict[str, BaseTrigger] = {
            "milestone": MilestoneTrigger(),
            "greeting": GreetingTrigger(),
            "stale": StaleTrigger(),
            "emotion": EmotionCareTrigger(),
            "curiosity": CuriosityTrigger(),
            "memory_anniversary": MemoryAnniversaryTrigger(),
            "random_recall": RandomRecallTrigger(),
            "info_share": InfoShareTrigger(settings.proactive_weather_location),
        }
        self._trigger_order: list[str] = [
            "curiosity",
            "milestone",
            "stale",
            "emotion",
            "greeting",
            "random_recall",
            "memory_anniversary",
            "info_share",
        ]
        self._started = False

    def _create_scheduler(self):
        if AsyncIOScheduler is not None:
            return AsyncIOScheduler(timezone="Asia/Shanghai")
        return _NoopScheduler()

    def start(self) -> None:
        if self._started or not settings.proactive_enabled:
            return

        if AsyncIOScheduler is None or CronTrigger is None:
            logger.warning("APScheduler 未安装，ProactiveManager 将以手动触发模式运行")
            self._started = True
            return

        self._scheduler = self._create_scheduler()
        self._register_jobs()
        self._scheduler.start()
        self._started = True
        try:
            asyncio.get_running_loop().create_task(self._recover_pending())
        except RuntimeError:
            pass
        logger.info("ProactiveManager 已启动")

    def refresh_schedule(self, ensure_started: bool = False) -> None:
        """刷新调度任务，供运行时配置更新后调用。"""
        if not self._started and not ensure_started:
            return
        if self._started:
            self.stop()
        if settings.proactive_enabled:
            self.start()

    def _register_jobs(self) -> None:
        if AsyncIOScheduler is None or CronTrigger is None:
            return

        self._scheduler.add_job(
            self._scan_milestone,
            trigger=CronTrigger.from_crontab(settings.proactive_milestone_cron),
            id="proactive_milestone",
            replace_existing=True,
        )
        self._scheduler.add_job(
            self._scan_greeting,
            trigger=CronTrigger.from_crontab(settings.proactive_greeting_cron),
            id="proactive_greeting",
            replace_existing=True,
        )
        self._scheduler.add_job(
            self._scan_stale,
            trigger=CronTrigger.from_crontab(settings.proactive_stale_cron),
            id="proactive_stale",
            replace_existing=True,
        )
        self._scheduler.add_job(
            self._scan_emotion,
            trigger=CronTrigger.from_crontab(settings.proactive_emotion_care_cron),
            id="proactive_emotion",
            replace_existing=True,
        )
        self._scheduler.add_job(
            self._scan_anniversary,
            trigger=CronTrigger.from_crontab(settings.proactive_anniversary_cron),
            id="proactive_anniversary",
            replace_existing=True,
        )
        self._scheduler.add_job(
            self._scan_recall,
            trigger=CronTrigger.from_crontab(settings.proactive_recall_cron),
            id="proactive_recall",
            replace_existing=True,
        )
        self._scheduler.add_job(
            self._scan_curiosity,
            trigger=CronTrigger.from_crontab(settings.proactive_curiosity_cron),
            id="proactive_curiosity",
            replace_existing=True,
        )
        self._scheduler.add_job(
            self._scan_info_share,
            trigger=CronTrigger.from_crontab(settings.proactive_info_share_cron),
            id="proactive_info_share",
            replace_existing=True,
        )
        self._scheduler.add_job(
            self._recover_pending,
            trigger=CronTrigger.from_crontab(settings.proactive_recovery_cron),
            id="proactive_recovery",
            replace_existing=True,
        )

    def stop(self) -> None:
        if not self._started:
            return
        self._scheduler.shutdown(wait=False)
        self._started = False
        logger.info("ProactiveManager 已停止")

    async def run_once(self, user_id: str, trigger_type: str = "manual", dry_run: bool = False) -> dict:
        user_id = normalize_user_id(user_id)
        mapped = "manual" if trigger_type == "manual" else trigger_type
        result = await self._check_user(user_id, trigger_type=mapped, dry_run=dry_run)
        return result or {"sent": False, "reason": "no_message"}

    def status(self, user_id: str) -> dict:
        user_id = normalize_user_id(user_id)
        return {
            "enabled": settings.proactive_enabled,
            "started": self._started,
            "quiet_hours": {
                "start": settings.proactive_quiet_hours_start,
                "end": settings.proactive_quiet_hours_end,
            },
            "last_sent": self._queue.last_sent(user_id),
            "pending": self._queue.pending_count(user_id),
            "daily_usage": self._cost.get_status(user_id),
            "monthly_usage": self._cost.get_monthly_status(user_id),
        }

    def queue(self, user_id: str, limit: int = 20) -> list[dict]:
        """返回当前待发送消息摘要。"""
        user_id = normalize_user_id(user_id)
        return self._queue.list_pending_summary(user_id=user_id, limit=limit)

    async def retry_message(self, msg_id: str) -> dict:
        """手动重试一条主动消息。"""
        row = self._queue.get(msg_id)
        if row is None:
            return {"ok": False, "reason": "not_found"}

        engine = self._engine_getter(row.user_id)
        delivered_channels: list[str] = []
        for channel in self._channels:
            delivered = await self._send_record_with_retry(
                channel=channel,
                user_id=row.user_id,
                content=row.content,
                msg_id=row.id,
            )
            if delivered > 0:
                delivered_channels.append(channel.name)

        if delivered_channels:
            self._queue.mark_sent(row.id, ",".join(delivered_channels))
            engine.record_proactive_message(row.content, msg_type=row.message_type)
            return {"ok": True, "message_id": row.id, "channel": ",".join(delivered_channels)}

        self._queue.mark_retry(
            row.id,
            "no_active_channel",
            base_delay_seconds=max(1, settings.proactive_retry_base_seconds),
        )
        return {"ok": False, "message_id": row.id, "reason": "no_active_channel"}

    def update_runtime_config(self, ensure_started: bool = False) -> None:
        """将 settings 的最新主动消息配置同步到运行时对象。"""
        self._cost.set_daily_limit(settings.proactive_daily_llm_limit)
        info_trigger = self._triggers.get("info_share")
        if info_trigger is not None:
            info_trigger._weather_location = settings.proactive_weather_location
        self.refresh_schedule(ensure_started=ensure_started)

    async def _scan_greeting(self) -> None:
        await self._scan_users("greeting")

    async def _scan_milestone(self) -> None:
        await self._scan_users("milestone")

    async def _scan_stale(self) -> None:
        await self._scan_users("stale")

    async def _scan_emotion(self) -> None:
        await self._scan_users("emotion")

    async def _scan_anniversary(self) -> None:
        await self._scan_users("memory_anniversary")

    async def _scan_recall(self) -> None:
        await self._scan_users("random_recall")

    async def _scan_curiosity(self) -> None:
        await self._scan_users("curiosity")

    async def _scan_info_share(self) -> None:
        await self._scan_users("info_share")

    async def _recover_pending(self) -> None:
        """恢复尚未发送成功的待发送主动消息。"""
        pending = self._queue.list_pending(limit=50)
        if not pending:
            return

        base_delay_seconds = max(1, settings.proactive_retry_base_seconds)
        for row in pending:
            delivered_channels: list[str] = []
            for channel in self._channels:
                delivered = await self._send_record_with_retry(
                    channel=channel,
                    user_id=row.user_id,
                    content=row.content,
                    msg_id=row.id,
                )
                if delivered > 0:
                    delivered_channels.append(channel.name)

            if delivered_channels:
                self._queue.mark_sent(row.id, ",".join(delivered_channels))
                engine = self._engine_getter(row.user_id)
                engine.record_proactive_message(row.content, msg_type=row.message_type)
            else:
                self._queue.mark_retry(
                    row.id,
                    "no_active_channel",
                    base_delay_seconds=base_delay_seconds,
                )

    async def _scan_users(self, trigger_type: str) -> None:
        user_ids = [normalize_user_id(u) for u in self._user_ids_provider() if u]
        if not user_ids:
            return
        await asyncio.gather(*(self._check_user(uid, trigger_type=trigger_type) for uid in user_ids))

    def _is_quiet_hour(self) -> bool:
        now_hour = datetime.now().hour
        start = settings.proactive_quiet_hours_start
        end = settings.proactive_quiet_hours_end
        if start == end:
            return False
        if start < end:
            return start <= now_hour < end
        return now_hour >= start or now_hour < end

    def _get_messenger(self, user_id: str, engine: object, allow_llm: bool) -> ProactiveMessenger:
        if user_id not in self._messengers:
            self._messengers[user_id] = ProactiveMessenger(
                personality=engine._personality,
                ltm=engine._long_term,
                graph=engine._graph,
                emotion_tracker=engine._emotion_tracker,
                llm_client=engine._llm if allow_llm else None,
            )
        messenger = self._messengers[user_id]
        messenger._llm = engine._llm if allow_llm else None
        messenger._engine = engine
        return messenger

    async def _check_user(self, user_id: str, trigger_type: str, dry_run: bool = False) -> dict | None:
        if not settings.proactive_enabled:
            return {"sent": False, "reason": "disabled", "dry_run": dry_run}
        if self._is_quiet_hour() and trigger_type != "manual":
            return {"sent": False, "reason": "quiet_hour", "dry_run": dry_run}

        engine = self._engine_getter(user_id)
        intimacy = float(getattr(engine._personality.profile, "intimacy", 0.1))
        allow_llm = self._cost.decide_llm(user_id, intimacy)

        messenger = self._get_messenger(user_id, engine, allow_llm=allow_llm)
        msg = self._select_message(messenger, trigger_type)
        if not msg:
            return {"sent": False, "reason": "no_message", "dry_run": dry_run}

        msg_type = msg.get("type", "generic")
        content = msg.get("content", "").strip()
        if not content:
            return {"sent": False, "reason": "empty_message", "dry_run": dry_run}

        # 加随机抖动，降低机械感。
        jitter = random.randint(0, 120)
        if trigger_type != "manual" and not dry_run:
            await asyncio.sleep(jitter / 100.0)

        dedupe_key = f"{msg_type}:{datetime.now().strftime('%Y-%m-%d')}"
        allowed, queue_reason = self._queue.can_enqueue(
            user_id=user_id,
            message_type=msg_type,
            dedupe_key=dedupe_key,
            cooldown_minutes=settings.proactive_message_cooldown_minutes,
        )
        if not allowed:
            return {"sent": False, "reason": queue_reason, "dry_run": dry_run}

        llm_used = bool(allow_llm)
        token_used = min(settings.proactive_token_budget, max(1, len(content) // 4))

        if dry_run:
            return {
                "sent": False,
                "dry_run": True,
                "would_send": True,
                "message_type": msg_type,
                "content": content,
                "llm_used": llm_used,
                "token_used": token_used,
                "dedupe_key": dedupe_key,
                "trigger_type": trigger_type,
            }

        row = self._queue.enqueue_if_allowed(
            user_id=user_id,
            message_type=msg_type,
            content=content,
            dedupe_key=dedupe_key,
            cooldown_minutes=settings.proactive_message_cooldown_minutes,
        )
        if row is None:
            return {"sent": False, "reason": "dedupe_or_cooldown"}

        delivered_channels: list[str] = []
        for channel in self._channels:
            delivered = await self._send_record_with_retry(channel, user_id, content, row.id)
            if delivered > 0:
                delivered_channels.append(channel.name)

        if delivered_channels:
            self._queue.mark_sent(row.id, ",".join(delivered_channels))
            engine.record_proactive_message(content, msg_type=msg_type)
            result = {
                "sent": True,
                "message_type": msg_type,
                "content": content,
                "llm_used": llm_used,
                "token_used": token_used,
                "trigger_type": trigger_type,
            }
        else:
            self._queue.mark_retry(
                row.id,
                "no_active_channel",
                base_delay_seconds=max(1, settings.proactive_retry_base_seconds),
            )
            result = {
                "sent": False,
                "reason": "no_active_channel",
                "message_type": msg_type,
                "content": content,
                "llm_used": llm_used,
                "token_used": token_used,
                "trigger_type": trigger_type,
            }

        self._cost.record(user_id=user_id, llm_used=llm_used, token_used=token_used)
        return result

    def _select_message(self, messenger: ProactiveMessenger, trigger_type: str) -> dict | None:
        """按触发器类型选择消息。"""
        if trigger_type in self._triggers:
            return self._triggers[trigger_type].check(messenger)

        # manual 或未知类型：按优先级依次尝试
        for name in self._trigger_order:
            trigger = self._triggers.get(name)
            if not trigger:
                continue
            msg = trigger.check(messenger)
            if msg:
                return msg

        # 兜底兼容旧逻辑（包含里程碑/纪念日等）
        return messenger.check_and_generate()

    async def _send_record_with_retry(
        self,
        channel: BaseChannel,
        user_id: str,
        content: str,
        msg_id: str,
    ) -> int:
        max_attempts = max(1, settings.proactive_retry_max_attempts)
        base_seconds = max(1, settings.proactive_retry_base_seconds)

        for attempt in range(1, max_attempts + 1):
            try:
                delivered = await channel.send(user_id, content)
                if delivered is None:
                    return 1
                try:
                    return max(0, int(delivered))
                except (TypeError, ValueError):
                    return 1 if delivered else 0
            except Exception as exc:
                if attempt >= max_attempts:
                    logger.warning("主动消息发送失败 channel=%s user=%s err=%s", channel.name, user_id, exc)
                    return 0
                await asyncio.sleep(base_seconds * (2 ** (attempt - 1)))
        return 0
