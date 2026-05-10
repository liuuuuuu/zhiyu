"""
知屿 (Zhiyu) 对话历史模型

持久化存储对话历史到 SQLite，支持按会话分组查看。
"""

import time
from uuid import uuid4

from sqlmodel import SQLModel, Field
from memory.models import get_engine, Session, register_user_for_engine
from config import get_runtime_db_path


class Conversation(SQLModel, table=True):
    """对话会话表。"""

    __tablename__ = "conversations"

    id: str = Field(default_factory=lambda: str(uuid4()), primary_key=True)
    user_id: str = Field(default="default", index=True, description="所属用户 ID")
    title: str = Field(default="新对话", max_length=200, description="会话标题")
    created_at: int = Field(default_factory=lambda: int(time.time()), description="创建时间")
    updated_at: int = Field(default_factory=lambda: int(time.time()), description="最后更新时间")
    turn_count: int = Field(default=0, ge=0, description="对话轮数")


class Message(SQLModel, table=True):
    """单条消息记录。"""

    __tablename__ = "messages"

    id: str = Field(default_factory=lambda: str(uuid4()), primary_key=True)
    user_id: str = Field(default="default", index=True, description="所属用户 ID")
    conversation_id: str = Field(description="所属会话 ID")
    role: str = Field(description="消息角色: user / assistant")
    content: str = Field(description="消息内容")
    created_at: int = Field(default_factory=lambda: int(time.time()), description="发送时间")


class ConversationStore:
    """对话历史存储管理器。"""

    def __init__(self, db_path: str | None = None, user_id: str = "default") -> None:
        self._user_id = user_id
        if db_path is None:
            self._engine = get_engine()
        elif db_path == ":memory:":
            # 测试场景：独立内存数据库
            from sqlmodel import create_engine
            self._engine = create_engine(
                "sqlite:///:memory:",
                echo=False,
                connect_args={"check_same_thread": False},
            )
        else:
            self._engine = get_engine(db_path or get_runtime_db_path())
        # 确保表存在
        SQLModel.metadata.create_all(self._engine)
        register_user_for_engine(self._engine, user_id, source="conversation_store")

    def create_conversation(self, title: str = "新对话") -> str:
        """创建新会话，返回会话 ID。"""
        conv = Conversation(title=title, user_id=self._user_id)
        with Session(self._engine) as session:
            session.add(conv)
            session.commit()
            session.refresh(conv)
            return conv.id

    def add_message(
        self, conversation_id: str, role: str, content: str,
    ) -> None:
        """添加一条消息到会话。"""
        msg = Message(
            conversation_id=conversation_id,
            user_id=self._user_id,
            role=role,
            content=content,
        )
        with Session(self._engine) as session:
            session.add(msg)
            # 更新会话的 updated_at 和 turn_count
            conv = session.get(Conversation, conversation_id)
            if conv:
                conv.updated_at = int(time.time())
                if role == "user":
                    conv.turn_count += 1
            session.commit()

    def get_messages(self, conversation_id: str) -> list[dict]:
        """获取会话的所有消息，按时间正序排列。"""
        with Session(self._engine) as session:
            messages = session.exec(
                __import__("sqlmodel").select(Message)
                .where(
                    Message.conversation_id == conversation_id,
                    Message.user_id == self._user_id,
                )
                .order_by(Message.created_at)
            ).all()

        return [
            {"role": m.role, "content": m.content, "created_at": m.created_at}
            for m in messages
        ]

    def list_conversations(
        self, limit: int = 20, offset: int = 0,
    ) -> list[dict]:
        """列出最近的会话，按更新时间倒序。"""
        from sqlmodel import select
        with Session(self._engine) as session:
            convs = session.exec(
                select(Conversation)
                .where(Conversation.user_id == self._user_id)
                .order_by(Conversation.updated_at.desc())
                .offset(offset)
                .limit(limit)
            ).all()

        now_ts = int(time.time())
        return [
            {
                "id": c.id,
                "title": c.title,
                "turn_count": c.turn_count,
                "created_at": c.created_at,
                "updated_at": c.updated_at,
                "minutes_ago": int((now_ts - c.updated_at) / 60),
            }
            for c in convs
        ]

    def update_title(self, conversation_id: str, title: str) -> None:
        """更新会话标题。"""
        with Session(self._engine) as session:
            conv = session.get(Conversation, conversation_id)
            if conv:
                conv.title = title
                session.add(conv)
                session.commit()

    def delete_conversation(self, conversation_id: str) -> bool:
        """删除会话及其所有消息。"""
        from sqlmodel import select
        with Session(self._engine) as session:
            # 删除所有消息
            messages = session.exec(
                select(Message).where(
                    Message.conversation_id == conversation_id,
                    Message.user_id == self._user_id,
                )
            ).all()
            for m in messages:
                session.delete(m)

            # 删除会话
            conv = session.get(Conversation, conversation_id)
            if not conv:
                return False
            session.delete(conv)
            session.commit()
            return True

    @property
    def total_conversations(self) -> int:
        """总会话数。"""
        from sqlmodel import select, func
        with Session(self._engine) as session:
            return session.exec(
                select(func.count()).select_from(Conversation)
                .where(Conversation.user_id == self._user_id)
            ).one()
