"""主动消息队列与去重。"""

from __future__ import annotations

import time
from sqlmodel import Session, select

from memory.models import ProactiveMessage, get_engine


class ProactiveMessageQueue:
    """内存 + SQLite 的轻量消息队列。"""

    def __init__(self, db_path: str) -> None:
        self._engine = get_engine(db_path)

    def enqueue_if_allowed(
        self,
        user_id: str,
        message_type: str,
        content: str,
        dedupe_key: str,
        cooldown_minutes: int,
    ) -> ProactiveMessage | None:
        allowed, _reason = self.can_enqueue(
            user_id=user_id,
            message_type=message_type,
            dedupe_key=dedupe_key,
            cooldown_minutes=cooldown_minutes,
        )
        if not allowed:
            return None

        now = int(time.time())
        with Session(self._engine) as session:

            row = ProactiveMessage(
                user_id=user_id,
                message_type=message_type,
                dedupe_key=dedupe_key,
                content=content,
                status="pending",
                next_retry_at=0,
                created_at=now,
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return row

    def list_pending(self, user_id: str | None = None, limit: int = 50) -> list[ProactiveMessage]:
        """列出已到重试时间的待发送消息。"""
        now = int(time.time())
        with Session(self._engine) as session:
            stmt = select(ProactiveMessage).where(
                ProactiveMessage.status == "pending",
                ProactiveMessage.next_retry_at <= now,
            ).order_by(ProactiveMessage.created_at.asc())
            if user_id:
                stmt = stmt.where(ProactiveMessage.user_id == user_id)
            rows = session.exec(stmt).all()
            return rows[:limit]

    def list_pending_summary(self, user_id: str | None = None, limit: int = 50) -> list[dict]:
        """返回待发送消息的摘要，方便 API 展示。"""
        rows = self.list_pending(user_id=user_id, limit=limit)
        return [
            {
                "id": row.id,
                "user_id": row.user_id,
                "message_type": row.message_type,
                "content": row.content,
                "dedupe_key": row.dedupe_key,
                "retry_count": row.retry_count,
                "next_retry_at": row.next_retry_at,
                "last_error": row.last_error,
                "created_at": row.created_at,
            }
            for row in rows
        ]

    def can_enqueue(
        self,
        user_id: str,
        message_type: str,
        dedupe_key: str,
        cooldown_minutes: int,
    ) -> tuple[bool, str]:
        """检查当前消息是否允许入队，不产生写入。"""
        now = int(time.time())
        cooldown_seconds = max(1, cooldown_minutes * 60)

        with Session(self._engine) as session:
            stmt = select(ProactiveMessage).where(
                ProactiveMessage.user_id == user_id,
                ProactiveMessage.message_type == message_type,
                ProactiveMessage.status == "sent",
            ).order_by(ProactiveMessage.sent_at.desc())
            last_sent = session.exec(stmt).first()
            if last_sent and last_sent.sent_at > 0:
                if now - last_sent.sent_at < cooldown_seconds:
                    return False, "cooldown"

            stmt_key = select(ProactiveMessage).where(
                ProactiveMessage.user_id == user_id,
                ProactiveMessage.dedupe_key == dedupe_key,
                ProactiveMessage.status.in_(["pending", "sent"]),
            )
            if session.exec(stmt_key).first() is not None:
                return False, "duplicate"

        return True, "ok"

    def mark_sent(self, msg_id: str, channel: str) -> None:
        with Session(self._engine) as session:
            row = session.get(ProactiveMessage, msg_id)
            if not row:
                return
            row.status = "sent"
            row.channel = channel
            row.sent_at = int(time.time())
            row.next_retry_at = 0
            session.add(row)
            session.commit()

    def mark_failed(self, msg_id: str, error: str) -> None:
        with Session(self._engine) as session:
            row = session.get(ProactiveMessage, msg_id)
            if not row:
                return
            row.retry_count += 1
            row.last_error = error[:300]
            row.status = "failed"
            row.next_retry_at = 0
            session.add(row)
            session.commit()

    def mark_retry(self, msg_id: str, error: str, base_delay_seconds: int = 2) -> None:
        """失败后保留 pending 状态，并设置下次重试时间。"""
        with Session(self._engine) as session:
            row = session.get(ProactiveMessage, msg_id)
            if not row:
                return
            row.retry_count += 1
            row.last_error = error[:300]
            row.status = "pending"
            row.next_retry_at = int(time.time()) + max(1, base_delay_seconds) * (2 ** (row.retry_count - 1))
            session.add(row)
            session.commit()

    def get(self, msg_id: str) -> ProactiveMessage | None:
        with Session(self._engine) as session:
            return session.get(ProactiveMessage, msg_id)

    def pending_count(self, user_id: str) -> int:
        with Session(self._engine) as session:
            stmt = select(ProactiveMessage).where(
                ProactiveMessage.user_id == user_id,
                ProactiveMessage.status == "pending",
            )
            return len(session.exec(stmt).all())

    def last_sent(self, user_id: str) -> dict | None:
        with Session(self._engine) as session:
            stmt = select(ProactiveMessage).where(
                ProactiveMessage.user_id == user_id,
                ProactiveMessage.status == "sent",
            ).order_by(ProactiveMessage.sent_at.desc())
            row = session.exec(stmt).first()
            if not row:
                return None
            return {
                "id": row.id,
                "message_type": row.message_type,
                "content": row.content,
                "sent_at": row.sent_at,
                "channel": row.channel,
            }
