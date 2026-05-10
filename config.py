"""
知屿 (Zhiyu) 全局配置模块

使用 Pydantic Settings 从 .env 文件和环境变量加载配置。
所有字段均提供合理默认值，确保未配置时也能启动。
"""

import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录（基于本文件位置计算，确保从任意工作目录运行都能找到 .env）
_PROJECT_ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """全局配置，自动从 .env 文件读取环境变量。"""

    # --- LLM Provider ---
    llm_provider: str = "deepseek"                # 提供商名称: deepseek / openai / ollama
    deepseek_api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model_name: str = "deepseek-chat"

    # --- Embedding API（DeepSeek 不提供 embedding 服务，需使用第三方） ---
    embedding_api_key: str = ""                 # Embedding 服务的 API Key（留空则复用 deepseek_api_key）
    embedding_base_url: str = ""                # Embedding 服务的 base_url（如 https://api.siliconflow.cn/v1）
    embedding_model_name: str = "text-embedding-v3"

    # --- 存储路径 ---
    db_path: str = "data/zhiyu.db"
    chroma_persist_dir: str = "data/chroma_data"

    # --- 记忆系统参数 ---
    short_term_max_rounds: int = 20
    long_term_token_budget: int = 2000
    chroma_top_k: int = 10
    chroma_similarity_threshold: float = 0.85  # 去重阈值（v2: 从 0.9 降至 0.85）

    # --- Token 预算分配（总预算 ~7500 tokens，DeepSeek 支持 32K+） ---
    system_prompt_token_budget: int = 500       # 人格设定
    short_term_token_budget: int = 4000         # 短期对话历史
    user_input_token_budget: int = 1000         # 用户输入（安全截断）

    # --- LLM 调用参数 ---
    max_retries: int = 3
    timeout: int = 30
    temperature: float = 0.7

    # --- API 鉴权（可选） ---
    api_access_token: str = ""  # 设置后启用 API Key 校验

    # --- 文件上传（Phase 10） ---
    max_file_size_mb: int = 10                    # 最大文件大小（MB）
    file_content_max_chars: int = 8000            # 文件内容最大字符数
    file_content_token_budget: int = 6000         # 文件内容 Token 预算
    file_followup_sticky_rounds: int = 6          # 文件上传后追问粘性轮数
    file_grounding_top_k: int = 6                 # 文件分块检索 top-k
    file_grounding_min_evidence: int = 2          # 非概览问答最小证据条数
    file_grounding_quote_max_chars: int = 120     # 证据引用最大展示字符数

    # --- 主动消息系统（Phase Proactive） ---
    proactive_enabled: bool = True
    proactive_quiet_hours_start: int = 23          # 静默开始小时（含）
    proactive_quiet_hours_end: int = 7             # 静默结束小时（不含）
    proactive_daily_llm_limit: int = 5             # 每日主动消息 LLM 上限
    proactive_message_cooldown_minutes: int = 60   # 同类型消息冷却分钟数
    proactive_token_budget: int = 300              # 每条主动消息预算 token
    proactive_retry_max_attempts: int = 3
    proactive_retry_base_seconds: int = 2
    proactive_recovery_cron: str = "*/10 * * * *"    # 每10分钟扫描待恢复消息

    proactive_greeting_cron: str = "*/30 * * * *"      # 每30分钟检查一次早晚安
    proactive_stale_cron: str = "0 */6 * * *"          # 每6小时检查久未联系
    proactive_emotion_care_cron: str = "*/45 * * * *"  # 每45分钟检查情绪关怀
    proactive_milestone_cron: str = "15 */12 * * *"   # 每12小时检查里程碑
    proactive_anniversary_cron: str = "30 9 * * *"    # 每天上午检查纪念日
    proactive_recall_cron: str = "0 11 * * *"         # 每天上午检查随机召回
    proactive_curiosity_cron: str = "0 */4 * * *"     # 每4小时检查好奇心
    proactive_info_share_cron: str = "0 8,19 * * *"   # 早晚信息分享
    proactive_weather_location: str = "Beijing"       # 天气查询地点
    proactive_webhook_url: str = ""                   # 外部 webhook 通道地址（可选）
    proactive_webhook_timeout_seconds: int = 10        # webhook 请求超时

    # --- 记忆写入触发条件 ---
    write_every_n_rounds: int = 5  # 每 N 轮触发一次裁决
    importance_threshold: float = 0.5  # 低于此值的 fact 直接丢弃

    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        # 允许通过环境变量覆盖 .env 中的值
        extra="ignore",
    )

    def ensure_data_dirs(self) -> None:
        """确保数据存储目录存在。"""
        Path(get_runtime_db_path()).parent.mkdir(parents=True, exist_ok=True)
        Path(self.chroma_persist_dir).mkdir(parents=True, exist_ok=True)


# 全局单例
settings = Settings()


def get_runtime_db_path() -> str:
    """获取当前运行时应使用的 SQLite 路径。"""
    return os.environ.get("ZHIYU_DB", settings.db_path)
