"""主动消息系统配置。"""

from dataclasses import dataclass, field


@dataclass
class ProactiveConfig:
    """主动消息系统的调度、用量和通道配置。"""

    enabled: bool = True
    quiet_hours_start: int = 23
    quiet_hours_end: int = 7
    daily_llm_limit: int = 5
    message_cooldown_minutes: int = 60
    token_budget: int = 300
    retry_max_attempts: int = 3
    retry_base_seconds: int = 2
    recovery_cron: str = "*/10 * * * *"

    # 各触发器 cron
    greeting_cron: str = "*/30 * * * *"
    stale_cron: str = "0 */6 * * *"
    emotion_care_cron: str = "*/45 * * * *"
    milestone_cron: str = "15 */12 * * *"
    anniversary_cron: str = "30 9 * * *"
    recall_cron: str = "0 11 * * *"
    curiosity_cron: str = "0 */4 * * *"
    info_share_cron: str = "0 8,19 * * *"

    # 通道配置
    weather_location: str = "Beijing"
    webhook_url: str = ""
    webhook_timeout_seconds: int = 10
