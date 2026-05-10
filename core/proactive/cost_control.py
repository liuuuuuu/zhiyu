"""主动消息成本控制。"""

from __future__ import annotations

import random
import time
from datetime import datetime

from sqlmodel import Session, select

from memory.models import ProactiveUsageDaily, get_engine


class CostController:
    """根据亲密度和每日上限决定是否允许 LLM。"""

    def __init__(self, db_path: str, daily_llm_limit: int) -> None:
        self._engine = get_engine(db_path)
        self._daily_llm_limit = daily_llm_limit

    @staticmethod
    def today_str() -> str:
        return datetime.now().strftime("%Y-%m-%d")

    def _get_or_create(self, user_id: str) -> ProactiveUsageDaily:
        today = self.today_str()
        with Session(self._engine) as session:
            stmt = select(ProactiveUsageDaily).where(
                ProactiveUsageDaily.user_id == user_id,
                ProactiveUsageDaily.usage_date == today,
            )
            row = session.exec(stmt).first()
            if row:
                return row

            row = ProactiveUsageDaily(user_id=user_id, usage_date=today)
            session.add(row)
            session.commit()
            session.refresh(row)
            return row

    def decide_llm(self, user_id: str, intimacy: float) -> bool:
        """分级策略。

        - intimacy < 0.3: 禁止 LLM
        - 0.3 <= intimacy <= 0.6: 50% 概率
        - intimacy > 0.6: 允许 LLM
        """
        usage = self._get_or_create(user_id)
        if usage.llm_count >= self._daily_llm_limit:
            return False

        if intimacy < 0.3:
            return False
        if intimacy <= 0.6:
            return random.random() < 0.5
        return True

    def record(self, user_id: str, llm_used: bool, token_used: int = 0) -> None:
        usage = self._get_or_create(user_id)
        with Session(self._engine) as session:
            row = session.get(ProactiveUsageDaily, usage.id)
            if not row:
                return

            if llm_used:
                row.llm_count += 1
            else:
                row.template_count += 1
            row.token_used += max(0, token_used)
            row.updated_at = int(time.time())
            session.add(row)
            session.commit()

    def get_status(self, user_id: str) -> dict:
        row = self._get_or_create(user_id)
        return {
            "date": row.usage_date,
            "llm_count": row.llm_count,
            "template_count": row.template_count,
            "token_used": row.token_used,
            "daily_llm_limit": self._daily_llm_limit,
            "remaining_llm": max(0, self._daily_llm_limit - row.llm_count),
        }

    def set_daily_limit(self, daily_llm_limit: int) -> None:
        self._daily_llm_limit = max(1, daily_llm_limit)

    def get_monthly_status(self, user_id: str) -> dict:
        month_prefix = datetime.now().strftime("%Y-%m")
        with Session(self._engine) as session:
            stmt = select(ProactiveUsageDaily).where(
                ProactiveUsageDaily.user_id == user_id,
                ProactiveUsageDaily.usage_date.startswith(month_prefix),
            )
            rows = session.exec(stmt).all()

        llm_count = sum(r.llm_count for r in rows)
        template_count = sum(r.template_count for r in rows)
        token_used = sum(r.token_used for r in rows)
        return {
            "month": month_prefix,
            "days": len(rows),
            "llm_count": llm_count,
            "template_count": template_count,
            "token_used": token_used,
        }
