"""
知屿 (Zhiyu) 数据模型定义

使用 SQLModel 定义记忆记录表结构，并提供数据库初始化函数。
所有时间字段统一使用 Unix 时间戳（秒）。
内置轻量级迁移：自动为旧表补齐新增列。
"""

import logging
import time
from pathlib import Path
from uuid import uuid4
from typing import Any

from sqlmodel import SQLModel, Field, Session, create_engine, select

logger = logging.getLogger(__name__)

# ── 模块级 Engine 缓存（按数据库路径区分）──────────
_engine_cache: dict[str, Any] = {}


def _normalize_db_path(db_path: str) -> str:
    """将数据库路径规范化为绝对路径字符串，便于单例比较。"""
    return str(Path(db_path).expanduser().resolve())


class MemoryRecord(SQLModel, table=True):
    """长期记忆记录表。

    与 ChromaDB 中的向量元数据保持字段对齐：
    - id → ChromaDB document ID
    - content → 向量化文本
    - category → 记忆分类（identity/preference/event/opinion/fact/relationship/summary）
    - importance → ChromaDB 元数据
    - created_at / last_access → ChromaDB 元数据
    - access_count → ChromaDB 元数据
    """

    __tablename__ = "memory_records"

    id: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        description="唯一标识，使用 UUID4",
    )
    user_id: str = Field(
        default="default",
        index=True,
        description="所属用户 ID",
    )
    content: str = Field(description="记忆内容，第三人称客观事实")
    category: str = Field(
        default="fact",
        description="记忆分类: identity/preference/event/opinion/fact/relationship/summary",
    )
    importance: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="重要程度，0.0 ~ 1.0",
    )
    created_at: int = Field(
        default_factory=lambda: int(time.time()),
        description="创建时间，Unix 时间戳（秒）",
    )
    last_access: int = Field(
        default_factory=lambda: int(time.time()),
        description="最后访问时间，Unix 时间戳（秒）",
    )
    access_count: int = Field(
        default=0,
        ge=0,
        description="被检索命中的次数",
    )
    keywords: str = Field(
        default="",
        description="关键词 JSON 数组字符串，如 '[\"加班\",\"项目A\"]'",
    )


class MemoryLink(SQLModel, table=True):
    """记忆关联表。

    记录两条记忆之间的关系，用于构建记忆图谱。
    关联类型：cause_effect（因果）、temporal（时序）、belongs_to（归属）、related_to（相关）。
    """

    __tablename__ = "memory_links"

    id: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        description="唯一标识",
    )
    source_id: str = Field(
        index=True,
        description="源记忆 ID",
    )
    target_id: str = Field(
        index=True,
        description="目标记忆 ID",
    )
    relation_type: str = Field(
        default="related_to",
        description="关联类型: cause_effect/temporal/belongs_to/related_to",
    )
    reason: str = Field(
        default="",
        description="关联原因说明",
    )
    user_id: str = Field(
        default="default",
        index=True,
        description="所属用户 ID",
    )
    created_at: int = Field(
        default_factory=lambda: int(time.time()),
        description="创建时间，Unix 时间戳",
    )


# ── Phase 9: 记忆透明度 ──────────────────────────


from dataclasses import dataclass as _dc, field as _field


@_dc
class RecalledMemory:
    """本轮对话召回的记忆条目。

    用于向用户展示 AI 在本轮回复中参考了哪些记忆。
    """

    memory_id: str
    content_preview: str  # 前 60 个字
    category: str  # identity/preference/event/opinion/relationship/fact
    score: float  # 最终检索得分（0~1）
    source: str  # "vector" | "graph" | "keyword"


class MemoryCorrection(SQLModel, table=True):
    """记忆纠错记录表。

    记录用户对记忆的每次修改操作。
    """

    __tablename__ = "memory_corrections"

    id: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        description="唯一标识",
    )
    memory_id: str = Field(
        index=True,
        description="被纠正的记忆 ID",
    )
    old_content: str = Field(
        default="",
        description="原始记忆内容",
    )
    new_content: str = Field(
        default="",
        description="纠正后的新内容",
    )
    source: str = Field(
        default="conversation",
        description="纠正来源: conversation/manual",
    )
    corrected_at: int = Field(
        default_factory=lambda: int(time.time()),
        description="纠正时间，Unix 时间戳",
    )
    user_id: str = Field(
        default="default",
        index=True,
        description="所属用户 ID",
    )


class ProactiveMessage(SQLModel, table=True):
    """主动消息记录表。

    记录消息去重键、发送状态、重试次数与通道结果。
    """

    __tablename__ = "proactive_messages"

    id: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        description="主动消息唯一 ID",
    )
    user_id: str = Field(default="default", index=True, description="所属用户 ID")
    message_type: str = Field(default="generic", index=True, description="消息类型")
    dedupe_key: str = Field(default="", index=True, description="去重键")
    content: str = Field(default="", description="消息内容")
    status: str = Field(default="pending", index=True, description="pending/sent/failed")
    channel: str = Field(default="", description="发送通道名称")
    retry_count: int = Field(default=0, ge=0, description="已重试次数")
    last_error: str = Field(default="", description="最后一次错误")
    next_retry_at: int = Field(default=0, description="下次可重试时间戳")
    created_at: int = Field(default_factory=lambda: int(time.time()), description="创建时间")
    sent_at: int = Field(default=0, description="发送时间")


class ProactiveUsageDaily(SQLModel, table=True):
    """主动消息每日用量统计表。"""

    __tablename__ = "proactive_usage_daily"

    id: str = Field(default_factory=lambda: str(uuid4()), primary_key=True)
    user_id: str = Field(default="default", index=True, description="所属用户 ID")
    usage_date: str = Field(default="", index=True, description="日期 YYYY-MM-DD")
    llm_count: int = Field(default=0, ge=0, description="LLM 生成次数")
    template_count: int = Field(default=0, ge=0, description="模板消息次数")
    token_used: int = Field(default=0, ge=0, description="累计 token")
    updated_at: int = Field(default_factory=lambda: int(time.time()), description="更新时间")


class KnownUser(SQLModel, table=True):
    """已知用户索引表。"""

    __tablename__ = "known_users"

    user_id: str = Field(primary_key=True, description="用户 ID")
    source: str = Field(default="unknown", description="用户来源: chat_engine/conversation_store/bootstrap")
    first_seen_at: int = Field(default_factory=lambda: int(time.time()), description="首次登记时间")
    last_seen_at: int = Field(default_factory=lambda: int(time.time()), description="最近登记时间")


def _add_column_if_missing(engine: create_engine, table_name: str, col_name: str, col_type: str, default_val: str) -> bool:
    """通用迁移辅助：为表添加缺失的列。"""
    try:
        import sqlalchemy
        with engine.connect() as conn:
            rows = conn.execute(
                sqlalchemy.text(f"PRAGMA table_info({table_name})")
            ).fetchall()
    except Exception as e:
        logger.warning("数据库迁移检查失败 (%s): %s", table_name, e)
        return False

    if not rows:
        return False  # 表不存在，create_all 会处理

    existing_columns = {row[1] for row in rows}
    if col_name in existing_columns:
        return False

    with engine.connect() as conn:
        try:
            conn.execute(
                sqlalchemy.text(
                    f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_type} DEFAULT {default_val}"
                )
            )
            conn.commit()
            logger.info("数据库迁移: 添加列 %s.%s (默认值: %s)", table_name, col_name, default_val)
            return True
        except Exception as e:
            logger.error("数据库迁移失败 (%s.%s): %s", table_name, col_name, e)
            return False


def _migrate_db(engine: create_engine) -> None:
    """轻量级数据库迁移：为旧表补齐缺失的列。

    检查所有表是否存在 SQLModel 定义的字段，
    缺失的列通过 ALTER TABLE ADD COLUMN 补齐。

    Args:
        engine: SQLAlchemy Engine 实例。
    """
    import sqlalchemy

    # ── memory_records 表 ──
    _add_column_if_missing(engine, "memory_records", "category", "TEXT", "'fact'")
    _add_column_if_missing(engine, "memory_records", "user_id", "TEXT", "'default'")
    _add_column_if_missing(engine, "memory_records", "keywords", "TEXT", "''")

    # ── personality_profile 表（Phase 6 多用户）──
    _add_column_if_missing(engine, "personality_profile", "user_id", "TEXT", "'default'")

    # ── conversations 表（Phase 6 多用户）──
    _add_column_if_missing(engine, "conversations", "user_id", "TEXT", "'default'")

    # ── messages 表（Phase 6 多用户）──
    _add_column_if_missing(engine, "messages", "user_id", "TEXT", "'default'")

    # ── memory_corrections 表（Phase 9 纠错日志）──
    _add_column_if_missing(engine, "memory_corrections", "user_id", "TEXT", "'default'")

    # ── proactive_messages 表（主动消息恢复）──
    _add_column_if_missing(engine, "proactive_messages", "next_retry_at", "INTEGER", "0")


def _touch_known_user(session: Session, user_id: str, source: str) -> None:
    """创建或刷新用户索引记录。"""
    now = int(time.time())
    row = session.get(KnownUser, user_id)
    if row is None:
        session.add(
            KnownUser(
                user_id=user_id,
                source=source,
                first_seen_at=now,
                last_seen_at=now,
            )
        )
        session.commit()
        return

    row.source = source or row.source
    row.last_seen_at = now
    session.add(row)
    session.commit()


def register_user_for_engine(engine: create_engine, user_id: str, source: str = "unknown") -> str:
    """在指定引擎上登记或刷新一个用户。"""
    from core.identifiers import normalize_user_id

    normalized = normalize_user_id(user_id)
    with Session(engine) as session:
        _touch_known_user(session, normalized, source)
    return normalized


def register_user(db_path: str, user_id: str, source: str = "unknown") -> str:
    """登记或刷新一个用户到全局用户索引。"""
    engine = get_engine(db_path)
    return register_user_for_engine(engine, user_id, source=source)


def list_registered_user_ids(db_path: str) -> list[str]:
    """读取已登记用户列表。"""
    engine = get_engine(db_path)
    with Session(engine) as session:
        rows = session.exec(select(KnownUser).order_by(KnownUser.last_seen_at.desc())).all()
    return [row.user_id for row in rows]


def bootstrap_user_registry(db_path: str) -> list[str]:
    """从已有业务表中回填全局用户索引。"""
    import sqlalchemy

    engine = get_engine(db_path)
    discovered: set[str] = set()
    tables = (
        "conversations",
        "messages",
        "memory_records",
        "memory_links",
        "memory_corrections",
        "personality_profile",
        "proactive_messages",
        "proactive_usage_daily",
    )

    with engine.connect() as conn:
        for table_name in tables:
            try:
                rows = conn.execute(sqlalchemy.text(f"SELECT DISTINCT user_id FROM {table_name}"))
            except Exception:
                continue
            for row in rows:
                user_id = row[0] if row and row[0] else ""
                if user_id:
                    discovered.add(user_id)

    for user_id in sorted(discovered):
        register_user(db_path, user_id, source="bootstrap")

    return list_registered_user_ids(db_path)


def get_engine(db_path: str | None = None) -> create_engine:
    """获取数据库引擎实例。

    同一路径返回同一个 Engine，不同路径使用各自的 Engine 缓存。

    Args:
        db_path: SQLite 数据库文件路径。仅首次调用时生效。

    Returns:
        SQLAlchemy Engine 实例。
    """
    if db_path is None:
        from config import get_runtime_db_path

        db_path = get_runtime_db_path()

    normalized = _normalize_db_path(db_path)
    engine = _engine_cache.get(normalized)
    if engine is None:
        engine = create_engine(
            f"sqlite:///{normalized}",
            echo=False,
            connect_args={"check_same_thread": False, "timeout": 30},
        )
        SQLModel.metadata.create_all(engine)
        _migrate_db(engine)
        _engine_cache[normalized] = engine
        logger.info("数据库引擎初始化完成: %s", normalized)
    return engine


def init_db(db_path: str) -> None:
    """初始化 SQLite 数据库，创建所有表并执行迁移。

    内部调用 get_engine() 确保单例，不再单独创建 Engine。

    Args:
        db_path: SQLite 数据库文件路径。
    """
    get_engine(db_path)
