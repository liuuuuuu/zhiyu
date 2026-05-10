"""
知屿 (Zhiyu) FastAPI 后端

提供 REST API 和 SSE 流式接口，支持多用户。
所有接口通过 user_id 隔离用户数据。
"""

import json
import logging
import asyncio

# 预静音第三方日志
for _early_mute in (
    "httpx", "httpcore", "openai", "urllib3",
    "chromadb", "posthog", "langchain", "tqdm",
):
    logging.getLogger(_early_mute).setLevel(logging.CRITICAL + 1)

from contextlib import asynccontextmanager
from typing import Any

import pydantic
from fastapi import FastAPI, HTTPException, Request, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import settings
from config import get_runtime_db_path
from core.identifiers import normalize_user_id
from core.startup_checks import run_startup_checks, format_startup_check_report

logger = logging.getLogger("zhiyu")

# ── 引擎池（按 user_id 管理）──────────────────────

_engines: dict[str, "ChatEngine"] = {}
_proactive_manager = None
_sse_broker = None
_ws_broker = None
_container = None


async def _websocket_send_json(websocket: WebSocket, send_lock: asyncio.Lock, payload: dict[str, Any]) -> None:
    async with send_lock:
        await websocket.send_json(payload)


async def _websocket_send_text(websocket: WebSocket, send_lock: asyncio.Lock, payload: str) -> None:
    async with send_lock:
        await websocket.send_text(payload)


def _get_container():
    """获取或创建全局服务容器。"""
    global _container
    if _container is None:
        from core.services import create_default_container
        _container = create_default_container(settings)
    return _container


def _get_engine(user_id: str) -> "ChatEngine":
    """获取或创建用户引擎（通过容器）。"""
    user_id = normalize_user_id(user_id)
    if user_id not in _engines:
        settings.ensure_data_dirs()
        from memory.models import init_db
        init_db(get_runtime_db_path())
        container = _get_container()
        _engines[user_id] = container.resolve("engine", user_id=user_id)
    return _engines[user_id]


def _list_proactive_user_ids() -> list[str]:
    """合并持久化用户索引与当前活跃引擎，作为主动消息扫描范围。"""
    from memory.models import list_registered_user_ids

    user_ids = list_registered_user_ids(get_runtime_db_path())
    for uid in _engines.keys():
        if uid not in user_ids:
            user_ids.append(uid)
    return user_ids or ["default"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时初始化，关闭时清理。"""
    check = run_startup_checks(settings, mode="api")
    if check.warnings:
        logger.warning(format_startup_check_report(check))
    if not check.ok:
        logger.error(format_startup_check_report(check))
        raise RuntimeError("配置检查失败，API 启动中止")

    settings.ensure_data_dirs()
    from memory.models import init_db
    db_path = get_runtime_db_path()
    init_db(db_path)
    from memory.models import bootstrap_user_registry
    bootstrap_user_registry(db_path)

    global _proactive_manager, _sse_broker
    from core.channels import ConsoleChannel, SSEBroker, WebSSEChannel, WebhookChannel
    from core.channels import WebSocketBroker, WebSocketChannel
    from core.proactive import ProactiveManager

    _sse_broker = SSEBroker()
    # 初始化 WebSocket Broker（供新 WebSocket 端点和主动消息使用）
    global _ws_broker
    _ws_broker = WebSocketBroker()
    channels = [WebSSEChannel(_sse_broker), ConsoleChannel(count_as_delivery=False), WebSocketChannel(_ws_broker)]
    if settings.proactive_webhook_url.strip():
        channels.append(WebhookChannel(settings.proactive_webhook_url, settings.proactive_webhook_timeout_seconds))

    _proactive_manager = ProactiveManager(
        channels=channels,
        engine_getter=_get_engine,
        user_ids_provider=_list_proactive_user_ids,
    )
    _proactive_manager.start()

    logger.info("知屿 API 服务启动")
    yield
    if _proactive_manager is not None:
        _proactive_manager.stop()
        _proactive_manager = None

    # 关闭所有引擎
    for uid, engine in _engines.items():
        engine.shutdown()
        if _container is not None:
            _container.reset_user(uid)
    _engines.clear()
    logger.info("知屿 API 服务关闭")


app = FastAPI(
    title="知屿 API",
    description="知屿 (Zhiyu) — 具有长期记忆的 AI 伴侣",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _extract_request_token(request: Request) -> str:
    """从请求头提取访问令牌。"""
    api_key = request.headers.get("X-API-Key", "").strip()
    if api_key:
        return api_key

    auth = request.headers.get("Authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()

    return ""


@app.middleware("http")
async def api_auth_middleware(request: Request, call_next):
    """最小 API 鉴权中间件。"""
    path = request.url.path

    # 非 API 路径或健康检查直接放行
    if not path.startswith("/api") or path == "/api/health":
        return await call_next(request)

    required_token = settings.api_access_token.strip()
    if not required_token:
        return await call_next(request)

    provided_token = _extract_request_token(request)
    if provided_token != required_token:
        return JSONResponse(
            status_code=401,
            content={"detail": "Unauthorized"},
        )

    return await call_next(request)


# ── Pydantic Models ──────────────────────────────


class ChatRequest(BaseModel):
    message: str = Field(..., description="用户消息")
    user_id: str = Field(default="default", description="用户 ID")
    file_paths: list[str] = Field(default_factory=list, description="已上传文件的本地路径列表")


class ChatResponse(BaseModel):
    reply: str
    round_count: int
    conversation_id: str
    recalled_memories: list[dict] = []


class NewChatRequest(BaseModel):
    user_id: str = Field(default="default", description="用户 ID")


class MemoryRequest(BaseModel):
    user_id: str = Field(default="default", description="用户 ID")
    category: str = Field(default="", description="按分类过滤")


class MemorySearchRequest(BaseModel):
    user_id: str = Field(default="default", description="用户 ID")
    keyword: str = Field(..., description="搜索关键词")


class MemoryDeleteRequest(BaseModel):
    user_id: str = Field(default="default", description="用户 ID")
    memory_id: str = Field(..., description="记忆 ID")


class MemoryUpdateRequest(BaseModel):
    user_id: str = Field(default="default", description="用户 ID")
    memory_id: str = Field(..., description="记忆 ID")
    new_content: str = Field(..., description="新记忆内容")


class UserRequest(BaseModel):
    user_id: str = Field(default="default", description="用户 ID")


class ProactiveStatusRequest(BaseModel):
    user_id: str = Field(default="default", description="用户 ID")


class ProactiveSendRequest(BaseModel):
    user_id: str = Field(default="default", description="用户 ID")
    trigger_type: str = Field(default="manual", description="触发类型")
    dry_run: bool = Field(default=False, description="仅预览不发送")


class ProactiveConfigRequest(BaseModel):
    enabled: bool | None = Field(default=None, description="总开关")
    daily_llm_limit: int | None = Field(default=None, description="每日 LLM 上限")
    cooldown_minutes: int | None = Field(default=None, description="消息冷却分钟")
    quiet_hours_start: int | None = Field(default=None, description="静默开始小时")
    quiet_hours_end: int | None = Field(default=None, description="静默结束小时")
    weather_location: str | None = Field(default=None, description="天气城市")
    greeting_cron: str | None = Field(default=None, description="问候调度 cron")
    stale_cron: str | None = Field(default=None, description="久未联系调度 cron")
    emotion_cron: str | None = Field(default=None, description="情绪关怀调度 cron")
    milestone_cron: str | None = Field(default=None, description="里程碑调度 cron")
    anniversary_cron: str | None = Field(default=None, description="纪念日调度 cron")
    recall_cron: str | None = Field(default=None, description="随机召回调度 cron")
    info_share_cron: str | None = Field(default=None, description="信息分享调度 cron")


class ProactiveRetryRequest(BaseModel):
    message_id: str = Field(..., description="主动消息 ID")


class ProactiveQueueRequest(BaseModel):
    user_id: str = Field(default="default", description="用户 ID")
    limit: int = Field(default=20, ge=1, le=100, description="返回数量上限")


class FileUploadResponse(BaseModel):
    file_id: str
    filename: str
    char_count: int
    message: str


# ── 聊天接口 ─────────────────────────────────────


@app.post("/api/chat")
async def chat_stream(req: ChatRequest):
    """流式聊天（SSE）。

    返回 Server-Sent Events 流，每行一个 JSON chunk。
    """
    engine = _get_engine(req.user_id)

    # 构建 response headers（含降级状态）
    resp_headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    guard = engine._embedding_guard
    if guard.is_degraded:
        resp_headers["X-Memory-Mode"] = "degraded"

    def event_generator():
        for chunk in engine.chat_stream(
            req.message,
            file_paths=req.file_paths if req.file_paths else None,
        ):
            yield f"data: {json.dumps({'chunk': chunk}, ensure_ascii=False)}\n\n"
        # Phase 9: 召回记忆事件（在 done 之前发送）
        recalled = engine._last_recalled
        if recalled:
            recalled_data = [
                {
                    "memory_id": rm.memory_id,
                    "content_preview": rm.content_preview,
                    "category": rm.category,
                    "score": rm.score,
                    "source": rm.source,
                }
                for rm in recalled
            ]
            yield f"data: {json.dumps({'recalled': recalled_data}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers=resp_headers,
    )


@app.post("/api/upload")
async def upload_file(
    file: UploadFile = File(..., description="上传文件"),
    user_id: str = "default",
) -> dict[str, Any]:
    """上传文件并解析内容。

    支持 .txt/.md/.csv/.json/.py/.js/.html/.xml/.yaml/.pdf/.docx/.xlsx 等格式。
    返回解析后的文件 ID、文件名和内容摘要。
    """
    import uuid as _uuid
    from pathlib import Path as _Path

    from core.file_parser import parse_file_bytes

    if not file.filename:
        raise HTTPException(status_code=400, detail="缺少文件名")

    # 读取文件数据
    data = await file.read()

    # 保存到临时目录
    upload_dir = _Path("data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_id = str(_uuid.uuid4())[:12]
    safe_name = f"{file_id}_{file.filename}"
    save_path = upload_dir / safe_name
    save_path.write_bytes(data)

    # 解析文件
    parsed = parse_file_bytes(file.filename, data, max_chars=settings.file_content_max_chars)
    if parsed is None:
        raise HTTPException(status_code=400, detail=f"不支持的文件格式或解析失败: {file.filename}")

    return {
        "file_id": file_id,
        "filename": parsed.filename,
        "file_path": str(save_path),
        "char_count": parsed.char_count,
        "truncated": parsed.truncated,
        "message": f"已上传 {parsed.filename} ({parsed.char_count} 字符)",
    }


@app.post("/api/chat/sync")
async def chat_sync(req: ChatRequest) -> ChatResponse:
    """同步聊天（非流式），返回完整回复。"""
    engine = _get_engine(req.user_id)
    result = engine.chat(
        req.message,
        file_paths=req.file_paths if req.file_paths else None,
    )
    return ChatResponse(
        reply=result.reply,
        round_count=result.round_count,
        conversation_id=result.conversation_id,
        recalled_memories=[
            {
                "memory_id": rm.memory_id,
                "content_preview": rm.content_preview,
                "category": rm.category,
                "score": rm.score,
                "source": rm.source,
            }
            for rm in result.recalled_memories
        ],
    )


@app.post("/api/chat/new")
async def new_chat(req: NewChatRequest) -> dict[str, Any]:
    """开始新对话。"""
    engine = _get_engine(req.user_id)
    result = engine.new_conversation()
    return result


# ── 记忆管理 ─────────────────────────────────────


@app.post("/api/memories")
async def list_memories(req: MemoryRequest) -> list[dict[str, Any]]:
    """列出记忆。"""
    engine = _get_engine(req.user_id)
    return engine.list_memories(req.category)


@app.post("/api/memories/search")
async def search_memories(req: MemorySearchRequest) -> list[dict[str, Any]]:
    """搜索记忆。"""
    engine = _get_engine(req.user_id)
    return engine.search_memories(req.keyword)


@app.post("/api/memories/delete")
async def delete_memory(req: MemoryDeleteRequest) -> dict[str, bool]:
    """删除记忆。"""
    engine = _get_engine(req.user_id)
    success = engine.delete_memory(req.memory_id)
    if not success:
        raise HTTPException(status_code=404, detail="记忆不存在")
    return {"deleted": True}


@app.post("/api/memories/update")
async def update_memory(req: MemoryUpdateRequest) -> dict[str, Any]:
    """更新记忆内容。"""
    engine = _get_engine(req.user_id)
    success = engine.update_memory(req.memory_id, req.new_content)
    if not success:
        raise HTTPException(status_code=404, detail="更新失败，记忆可能不存在")
    return {"updated": True}


@app.post("/api/memories/corrections")
async def list_corrections(req: UserRequest) -> list[dict[str, Any]]:
    """查看纠错历史。"""
    engine = _get_engine(req.user_id)
    return engine.list_corrections()


@app.post("/api/memories/export")
async def export_memories(req: UserRequest) -> dict[str, Any]:
    """导出记忆。"""
    engine = _get_engine(req.user_id)
    return engine.export_memories()


@app.post("/api/memories/import")
async def import_memories(req: UserRequest) -> dict[str, Any]:
    """导入记忆。"""
    engine = _get_engine(req.user_id)
    try:
        return engine.import_memories()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


# ── 统计 ─────────────────────────────────────────


@app.post("/api/personality")
async def get_personality(req: UserRequest) -> dict[str, Any]:
    """获取性格档案。"""
    engine = _get_engine(req.user_id)
    return engine.get_personality_stats()


@app.post("/api/memories/stats")
async def get_memory_stats(req: UserRequest) -> dict[str, Any]:
    """获取记忆统计。"""
    engine = _get_engine(req.user_id)
    return engine.get_memory_stats()


# ── 对话历史 ─────────────────────────────────────


@app.post("/api/conversations")
async def list_conversations(req: UserRequest) -> list[dict[str, Any]]:
    """列出历史对话。"""
    engine = _get_engine(req.user_id)
    return engine.list_conversations()


@app.get("/api/conversations/{conversation_id}/messages")
async def get_conversation_messages(
    conversation_id: str,
    user_id: str = "default",
) -> list[dict[str, Any]]:
    """获取会话消息。"""
    engine = _get_engine(user_id)
    return engine.get_conversation_messages(conversation_id)


# ── 健康检查 ─────────────────────────────────────


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "version": "2.0.0",
        "auth_enabled": bool(settings.api_access_token.strip()),
    }


# ── 主动消息 ─────────────────────────────────────


@app.post("/api/proactive/status")
async def proactive_status(req: ProactiveStatusRequest) -> dict[str, Any]:
    if _proactive_manager is None:
        raise HTTPException(status_code=503, detail="proactive manager not ready")
    return _proactive_manager.status(req.user_id)


@app.post("/api/proactive/queue")
async def proactive_queue(req: ProactiveQueueRequest) -> list[dict[str, Any]]:
    if _proactive_manager is None:
        raise HTTPException(status_code=503, detail="proactive manager not ready")
    return _proactive_manager.queue(req.user_id, limit=req.limit)


@app.post("/api/proactive/send")
async def proactive_send(req: ProactiveSendRequest) -> dict[str, Any]:
    if _proactive_manager is None:
        raise HTTPException(status_code=503, detail="proactive manager not ready")
    return await _proactive_manager.run_once(
        req.user_id,
        trigger_type=req.trigger_type,
        dry_run=req.dry_run,
    )


@app.post("/api/proactive/config")
async def proactive_config(req: ProactiveConfigRequest) -> dict[str, Any]:
    if req.enabled is not None:
        settings.proactive_enabled = req.enabled
    if req.daily_llm_limit is not None and req.daily_llm_limit > 0:
        settings.proactive_daily_llm_limit = req.daily_llm_limit
    if req.cooldown_minutes is not None and req.cooldown_minutes > 0:
        settings.proactive_message_cooldown_minutes = req.cooldown_minutes
    if req.quiet_hours_start is not None and 0 <= req.quiet_hours_start <= 23:
        settings.proactive_quiet_hours_start = req.quiet_hours_start
    if req.quiet_hours_end is not None and 0 <= req.quiet_hours_end <= 23:
        settings.proactive_quiet_hours_end = req.quiet_hours_end
    if req.weather_location:
        settings.proactive_weather_location = req.weather_location.strip() or settings.proactive_weather_location
    if req.greeting_cron:
        settings.proactive_greeting_cron = req.greeting_cron
    if req.stale_cron:
        settings.proactive_stale_cron = req.stale_cron
    if req.emotion_cron:
        settings.proactive_emotion_care_cron = req.emotion_cron
    if req.milestone_cron:
        settings.proactive_milestone_cron = req.milestone_cron
    if req.anniversary_cron:
        settings.proactive_anniversary_cron = req.anniversary_cron
    if req.recall_cron:
        settings.proactive_recall_cron = req.recall_cron
    if req.info_share_cron:
        settings.proactive_info_share_cron = req.info_share_cron

    if _proactive_manager is not None:
        _proactive_manager.update_runtime_config(ensure_started=True)

    return {
        "enabled": settings.proactive_enabled,
        "daily_llm_limit": settings.proactive_daily_llm_limit,
        "cooldown_minutes": settings.proactive_message_cooldown_minutes,
        "quiet_hours_start": settings.proactive_quiet_hours_start,
        "quiet_hours_end": settings.proactive_quiet_hours_end,
        "weather_location": settings.proactive_weather_location,
        "greeting_cron": settings.proactive_greeting_cron,
        "stale_cron": settings.proactive_stale_cron,
        "emotion_cron": settings.proactive_emotion_care_cron,
        "milestone_cron": settings.proactive_milestone_cron,
        "anniversary_cron": settings.proactive_anniversary_cron,
        "recall_cron": settings.proactive_recall_cron,
        "info_share_cron": settings.proactive_info_share_cron,
    }


@app.post("/api/proactive/retry")
async def proactive_retry(req: ProactiveRetryRequest) -> dict[str, Any]:
    if _proactive_manager is None:
        raise HTTPException(status_code=503, detail="proactive manager not ready")
    return await _proactive_manager.retry_message(req.message_id)


@app.get("/api/proactive/events")
async def proactive_events(request: Request, user_id: str = "default"):
    if _sse_broker is None:
        raise HTTPException(status_code=503, detail="sse broker not ready")

    queue = await _sse_broker.subscribe(normalize_user_id(user_id))

    async def event_generator():
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {payload}\n\n"
                except TimeoutError:
                    yield "event: ping\ndata: {}\n\n"
        finally:
            await _sse_broker.unsubscribe(normalize_user_id(user_id), queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── WebSocket 聊天端点（移动端用）───────────────────────


@app.websocket("/api/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """WebSocket 实时聊天端点。

    协议：
    1. 连接后客户端先发 auth 消息：{"type":"auth","token":"...","user_id":"default"}
    2. 聊天消息：{"type":"chat","content":"你好"}
    3. 服务端回复 chunks：{"type":"chunk","content":"你"} → {"type":"done"}
    4. 心跳：客户端每 30s 发 {"type":"ping"} → 回复 {"type":"pong"}
    5. 主动消息推送：{"type":"proactive","content":"..."}
    """
    await websocket.accept()
    user_id = "default"
    authenticated = False
    proactive_queue = None
    proactive_task = None
    send_lock = asyncio.Lock()

    try:
        # ── 握手：等待 auth 消息 ──
        try:
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=10.0)
            handshake = json.loads(raw)
        except (TimeoutError, json.JSONDecodeError, WebSocketDisconnect):
            await websocket.close(code=4001, reason="auth timeout or invalid")
            return

        if handshake.get("type") != "auth":
            await websocket.close(code=4001, reason="first message must be auth")
            return

        # 验证 token
        token = handshake.get("token", "")
        required = settings.api_access_token.strip()
        if required and token != required:
            await websocket.close(code=4001, reason="invalid token")
            return

        user_id = normalize_user_id(handshake.get("user_id", "default"))
        authenticated = True
        engine = _get_engine(user_id)

        # 注册主动消息队列
        if _ws_broker is not None:
            proactive_queue = await _ws_broker.subscribe(user_id)

        # 发送确认
        await _websocket_send_json(websocket, send_lock, {"type": "auth_ok", "user_id": user_id})

        # ── 后台任务：推送主动消息 ──
        async def _proactive_pusher():
            try:
                while True:
                    if proactive_queue is None:
                        await asyncio.sleep(1)
                        continue
                    try:
                        payload = await asyncio.wait_for(proactive_queue.get(), timeout=30.0)
                        await _websocket_send_text(websocket, send_lock, payload)
                    except TimeoutError:
                        continue
            except Exception:
                pass

        if proactive_queue is not None:
            proactive_task = asyncio.create_task(_proactive_pusher())

        # ── 主循环：接收用户消息 → 流式回复 ──
        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)
            msg_type = data.get("type", "")

            if msg_type == "ping":
                await _websocket_send_json(websocket, send_lock, {"type": "pong"})
                continue

            if msg_type != "chat":
                continue

            content = data.get("content", "").strip()
            if not content:
                continue

            # 流式回复
            try:
                for chunk in engine.chat_stream(content):
                    await _websocket_send_json(
                        websocket,
                        send_lock,
                        {
                            "type": "chunk",
                            "content": chunk,
                        },
                    )
                await _websocket_send_json(
                    websocket,
                    send_lock,
                    {
                        "type": "done",
                        "conv_id": engine._conversation_id or "",
                    },
                )
            except Exception as e:
                await _websocket_send_json(
                    websocket,
                    send_lock,
                    {
                        "type": "error",
                        "content": f"生成失败: {e}",
                    },
                )

    except WebSocketDisconnect:
        logger.info("WebSocket 断开: user=%s", user_id)
    except Exception as e:
        logger.error("WebSocket 错误 (user=%s): %s", user_id, e)
    finally:
        # 清理
        if proactive_task is not None:
            proactive_task.cancel()
        if authenticated and _ws_broker is not None and proactive_queue is not None:
            await _ws_broker.unsubscribe(user_id, proactive_queue)
