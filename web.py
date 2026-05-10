"""
知屿 (Zhiyu) Web UI — Gradio 界面

基于 Gradio Blocks 构建的 Web 交互界面，通过 ChatEngine 处理对话。
包含：聊天界面 + 记忆管理 + 记忆可视化 + 对话历史。
"""

import logging
import warnings
from datetime import datetime
from typing import Any

warnings.filterwarnings(
    "ignore",
    message="Please use `import python_multipart` instead.",
    category=PendingDeprecationWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"(?s).*on_event is deprecated, use lifespan event handlers instead.*",
    category=DeprecationWarning,
)

import gradio as gr

# ── 预静音第三方日志 ──
for _early_mute in (
    "httpx", "httpcore", "openai", "urllib3",
    "chromadb", "posthog", "langchain", "tqdm",
):
    logging.getLogger(_early_mute).setLevel(logging.CRITICAL + 1)

from config import settings
from config import get_runtime_db_path
from core.startup_checks import run_startup_checks, format_startup_check_report
from web_runtime import WebRuntime

logger = logging.getLogger("zhiyu")


# ═══════════════════════════════════════════════════
#  全局引擎
# ═══════════════════════════════════════════════════

settings.ensure_data_dirs()
_check = run_startup_checks(settings, mode="web")
if not _check.ok:
    raise RuntimeError(format_startup_check_report(_check))

_runtime = WebRuntime(settings, get_runtime_db_path)
_engine = _runtime.engine_proxy
_proactive_manager = _runtime.proactive_manager
_proactive_inbox = _runtime.proactive_inbox


def _ensure_proactive_started() -> None:
    """在 Web UI 加载后启动主动消息后台服务。"""
    _proactive_manager.start()


# ═══════════════════════════════════════════════════
#  聊天核心逻辑
# ═══════════════════════════════════════════════════

def _normalize_history(history):
    """将 history 统一为 Gradio 6 兼容的 dict 格式。

    Gradio 6 的 preprocess 返回 NormalizedMessageDict（content 为 list），
    但我们 yield 回去时用简单 dict（content 为 str）也是合法的。
    此函数确保无论输入格式如何，输出的每个消息都有 role 和 content。
    """
    if not history:
        return []
    normalized = []
    for msg in history:
        if isinstance(msg, dict) and "role" in msg and "content" in msg:
            normalized.append(msg)
        elif isinstance(msg, (list, tuple)) and len(msg) == 2:
            # 旧版 tuple 格式兼容：(user_text, bot_text)
            normalized.append({"role": "user", "content": str(msg[0])})
            normalized.append({"role": "assistant", "content": str(msg[1])})
        elif hasattr(msg, "role") and hasattr(msg, "content"):
            normalized.append({"role": msg.role, "content": msg.content})
        # 其他格式直接跳过，避免 _check_format 报错
    return normalized


def _format_timestamp(ts: int) -> str:
    if not ts:
        return "—"
    try:
        return datetime.fromtimestamp(ts).strftime("%m-%d %H:%M")
    except Exception:
        return str(ts)


def proactive_status() -> str:
    """返回主动消息系统状态。"""
    status = _proactive_manager.status("default")
    last_sent = status.get("last_sent") or {}
    daily = status.get("daily_usage") or {}
    monthly = status.get("monthly_usage") or {}
    quiet_hours = status.get("quiet_hours") or {}

    lines = [
        "### ⏰ 主动消息状态",
        f"- 总开关: {'开启' if status.get('enabled') else '关闭'}",
        f"- 后台调度: {'运行中' if status.get('started') else '未启动'}",
        f"- 静默时段: {quiet_hours.get('start', 0)}:00 - {quiet_hours.get('end', 0)}:00",
        f"- 今日 LLM 用量: {daily.get('llm_count', 0)} / {daily.get('daily_llm_limit', 0)}",
        f"- 今日模板消息: {daily.get('template_count', 0)}",
        f"- 今日 token: {daily.get('token_used', 0)}",
        f"- 本月 LLM 次数: {monthly.get('llm_count', 0)}",
        f"- 待发送队列: {status.get('pending', 0)}",
    ]

    if last_sent:
        lines.extend([
            "",
            "### 最近发送",
            f"- 类型: {last_sent.get('message_type', 'unknown')}",
            f"- 时间: {_format_timestamp(int(last_sent.get('sent_at', 0) or 0))}",
            f"- 通道: {last_sent.get('channel', 'unknown') or 'unknown'}",
            f"- 内容: {last_sent.get('content', '')}",
        ])
    else:
        lines.extend(["", "### 最近发送", "- 暂无发送记录"])

    return "\n".join(lines)


def proactive_queue() -> str:
    """返回待发送主动消息队列。"""
    rows = _proactive_manager.queue("default", limit=20)
    if not rows:
        return "### 📥 待发送队列\n\n暂无待发送消息"

    lines = ["### 📥 待发送队列", "", "| ID | 类型 | 内容 | 重试 | 下次重试 | 错误 |", "|---|---|---|---:|---|---|"]
    for row in rows:
        content = str(row.get("content", ""))
        if len(content) > 40:
            content = content[:37] + "..."
        lines.append(
            f"| {str(row.get('id', ''))[:8]} | {row.get('message_type', '')} | {content} | "
            f"{row.get('retry_count', 0)} | {_format_timestamp(int(row.get('next_retry_at', 0) or 0))} | {row.get('last_error', '')[:20]} |"
        )
    return "\n".join(lines)


def proactive_inbox() -> str:
    """返回 Web UI 内部收件箱。"""
    if not _proactive_inbox:
        return "### 📨 收件箱\n\n暂无记录到 Web UI 的主动消息"

    lines = ["### 📨 收件箱", ""]
    for item in _proactive_inbox[:10]:
        lines.append(
            f"- **{item['time']}** · [{item['channel']}] {item['trigger_type']} · {item['content']}"
        )
    return "\n".join(lines)


def proactive_dashboard() -> tuple[str, str, str]:
    """生成主动消息面板的三个核心区块。"""
    return proactive_status(), proactive_queue(), proactive_inbox()


def _bootstrap_web_runtime() -> str:
    """在 Web 页面加载时完成一次性初始化。"""
    status_text, removed = _runtime.bootstrap()
    _ensure_proactive_started()
    if removed > 0:
        gr.Info(f"启动时清理了 {removed} 条过期记忆")
    return status_text


async def proactive_send(trigger_type: str = "manual", dry_run: bool = False) -> tuple[str, str, str, str]:
    """手动触发一条主动消息。"""
    result = await _proactive_manager.run_once("default", trigger_type=trigger_type, dry_run=dry_run)
    if result.get("dry_run"):
        summary = (
            "### ✍️ 主动消息预览\n"
            f"- 触发器: {result.get('trigger_type', trigger_type)}\n"
            f"- 消息类型: {result.get('message_type', 'unknown')}\n"
            f"- 预览内容: {result.get('content', '')}\n"
            f"- LLM: {'是' if result.get('llm_used') else '否'}\n"
            f"- token 预算估计: {result.get('token_used', 0)}"
        )
    elif result.get("sent"):
        summary = (
            "### ✅ 主动消息已发送\n"
            f"- 触发器: {result.get('trigger_type', trigger_type)}\n"
            f"- 消息类型: {result.get('message_type', 'unknown')}\n"
            f"- 内容: {result.get('content', '')}\n"
            f"- LLM: {'是' if result.get('llm_used') else '否'}\n"
            f"- token 预算估计: {result.get('token_used', 0)}"
        )
    else:
        summary = (
            "### ⚠️ 未发送主动消息\n"
            f"- 原因: {result.get('reason', 'unknown')}\n"
            f"- 触发器: {result.get('trigger_type', trigger_type)}"
        )

    return summary, proactive_status(), proactive_queue(), proactive_inbox()


def proactive_config(
    enabled: bool,
    daily_llm_limit: int,
    cooldown_minutes: int,
    quiet_hours_start: int,
    quiet_hours_end: int,
    weather_location: str,
) -> tuple[str, str, str, str]:
    """更新主动消息运行时配置。"""
    settings.proactive_enabled = bool(enabled)
    settings.proactive_daily_llm_limit = max(1, int(daily_llm_limit))
    settings.proactive_message_cooldown_minutes = max(1, int(cooldown_minutes))
    settings.proactive_quiet_hours_start = max(0, min(23, int(quiet_hours_start)))
    settings.proactive_quiet_hours_end = max(0, min(23, int(quiet_hours_end)))
    if weather_location.strip():
        settings.proactive_weather_location = weather_location.strip()

    _proactive_manager.update_runtime_config(ensure_started=True)

    return (
        "### ⚙️ 配置已更新\n"
        f"- 总开关: {'开启' if settings.proactive_enabled else '关闭'}\n"
        f"- 每日 LLM 上限: {settings.proactive_daily_llm_limit}\n"
        f"- 冷却分钟: {settings.proactive_message_cooldown_minutes}\n"
        f"- 静默时段: {settings.proactive_quiet_hours_start}:00 - {settings.proactive_quiet_hours_end}:00\n"
        f"- 天气城市: {settings.proactive_weather_location}",
        proactive_status(),
        proactive_queue(),
        proactive_inbox(),
    )


def chat_stream(user_input: str, history: list, files: list | None = None):
    """处理用户消息，流式生成回复。支持文件附件。"""
    history = _normalize_history(history)

    if not user_input.strip():
        yield history
        return

    # Phase 10: 解析上传文件
    file_paths: list[str] = []
    file_display_parts: list[str] = []
    if files:
        for f in files:
            if isinstance(f, dict) and "name" in f:
                file_paths.append(f["name"])
                file_display_parts.append(f"📎 {f['name']}")
            elif isinstance(f, str):
                file_paths.append(f)
                from pathlib import Path
                file_display_parts.append(f"📎 {Path(f).name}")
    if file_display_parts:
        user_input = f"{' '.join(file_display_parts)}\n{user_input}"

    # 3. 流式生成（Gradio 6 使用 dict 格式）
    try:
        reply = ""
        history = history + [
            {"role": "user", "content": user_input},
            {"role": "assistant", "content": ""},
        ]
        for chunk in _engine.chat_stream(user_input, file_paths=file_paths if file_paths else None):
            reply += chunk
            history[-1] = {"role": "assistant", "content": reply}
            yield history

        # Phase 9: 在回复后附上召回记忆来源
        recalled = _engine._last_recalled
        if recalled:
            sources = []
            for rm in recalled:
                src_label = {"vector": "🔍", "graph": "🔗", "keyword": "📝"}.get(rm.source, "📌")
                sources.append(f"{src_label} [{rm.category}] {rm.content_preview}")
            memory_hint = "\n\n" + "---\n*记忆来源：* " + " | ".join(sources)
            history[-1] = {"role": "assistant", "content": reply + memory_hint}
            yield history

    except Exception as e:
        reply = f"（生成失败: {e}）"
        history[-1] = {"role": "assistant", "content": reply}
        yield history
        return


def new_chat():
    """开始新对话。"""
    result = _engine.new_conversation()
    return [], f"已开始新对话 · 记忆 {result['memory_count']} 条"


# ═══════════════════════════════════════════════════
#  记忆管理
# ═══════════════════════════════════════════════════

def memory_list(category: str = ""):
    """列出记忆，返回 Markdown 表格。"""
    memories = _engine.list_memories(category)
    if not memories:
        return "暂无记忆"

    cat_labels = {
        "identity": "👤 身份", "preference": "💜 偏好",
        "event": "📅 事件", "opinion": "💭 观点",
        "relationship": "💞 关系", "fact": "📋 事实",
        "summary": "📝 摘要",
    }

    lines = [f"| # | 分类 | 内容 | 重要度 | 访问 | 天数前 |",
             "|---|------|------|--------|------|--------|"]
    for i, m in enumerate(memories, 1):
        cat_label = cat_labels.get(m["category"], m["category"])
        content = m["content"][:60] + ("..." if len(m["content"]) > 60 else "")
        lines.append(
            f"| {i} | {cat_label} | {content} | {m['importance']:.1f} | "
            f"{m['access_count']} | {m['days_since_access']:.0f}d |"
        )
    return "\n".join(lines)


def memory_search(keyword: str = ""):
    """搜索记忆。"""
    if not keyword.strip():
        return "请输入关键词"
    matched = _engine.search_memories(keyword)
    if not matched:
        return f"未找到包含「{keyword}」的记忆"
    lines = []
    for i, m in enumerate(matched, 1):
        lines.append(f"**{i}.** [{m['category']}] {m['content'][:100]}")
    return "\n\n".join(lines) + f"\n\n共 {len(matched)} 条匹配"


def memory_delete(idx_str: str = ""):
    """删除记忆。"""
    if not idx_str.strip():
        return "请输入编号"
    all_memories = _engine.list_memories()
    try:
        idx = int(idx_str.strip()) - 1
        if 0 <= idx < len(all_memories):
            target = all_memories[idx]
            success = _engine.delete_memory(target["id"])
            return "已删除" if success else "删除失败"
    except ValueError:
        pass
    return "无效的编号"


def memory_edit(idx_str: str = "", new_content: str = ""):
    """编辑指定编号的记忆。"""
    if not idx_str.strip():
        return "请输入编号"
    if not new_content.strip():
        return "请输入新内容"
    all_memories = _engine.list_memories()
    try:
        idx = int(idx_str.strip()) - 1
        if 0 <= idx < len(all_memories):
            target = all_memories[idx]
            success = _engine.update_memory(target["id"], new_content.strip())
            return "更新成功 ✅" if success else "更新失败 ❌"
    except ValueError:
        pass
    return "无效的编号"


def corrections_list():
    """查看纠错历史。"""
    corrections = _engine.list_corrections()
    if not corrections:
        return "暂无纠错记录"

    from datetime import datetime
    lines = [f"| # | 时间 | 记忆ID | 原内容 | 新内容 | 来源 |",
             "|---|------|--------|--------|--------|------|"]
    for i, c in enumerate(corrections, 1):
        ts = c.get("corrected_at", 0)
        time_str = datetime.fromtimestamp(ts).strftime("%m-%d %H:%M") if ts else "—"
        old = c.get("old_content", "")[:25] + ("..." if len(c.get("old_content", "")) > 25 else "")
        new = c.get("new_content", "")[:25] + ("..." if len(c.get("new_content", "")) > 25 else "")
        mid = c.get("memory_id", "")[:8]
        src = c.get("source", "conversation")
        lines.append(f"| {i} | {time_str} | {mid} | {old} | {new} | {src} |")
    return "\n".join(lines)


def memory_export():
    """导出所有记忆到 JSON 文件。"""
    result = _engine.export_memories()
    return f"✅ 已导出 **{result['count']}** 条记忆\n\n文件: `{result['filepath']}`\n分类: {', '.join(result['categories'])}"


def memory_import():
    """从 JSON 文件导入记忆。"""
    try:
        result = _engine.import_memories()
        return (
            f"📦 导入完成\n\n"
            f"- 总计: {result['total']} 条\n"
            f"- ✅ 成功: {result['imported']} 条\n"
            f"- ⏭️ 跳过（重复）: {result['skipped']} 条\n"
            f"- ❌ 失败: {result['failed']} 条"
        )
    except FileNotFoundError as e:
        return f"❌ 未找到导入文件: {e}"
    except Exception as e:
        return f"❌ 导入失败: {e}"


def timeline_render():
    """生成并渲染时间线。"""
    try:
        from core.timeline import RelationshipTimeline
        from memory.models import get_engine
        from config import get_runtime_db_path

        db_engine = get_engine(get_runtime_db_path())
        tl = RelationshipTimeline(db_engine, user_id=_engine._user_id)
        return tl.format_timeline_markdown()
    except Exception as e:
        return f"❌ 时间线生成失败: {e}"


def personality_info():
    """显示性格档案信息。"""
    stats = _engine.get_personality_stats()
    bar = lambda v: "█" * int(v * 10) + "░" * (10 - int(v * 10))
    lines = [
        "### 🎭 性格档案",
        "",
        f"| 维度 | 值 | 图表 |",
        f"|------|------|------|",
        f"| 温暖度 | {stats['warmth']:.2f} | {bar(stats['warmth'])} |",
        f"| 话多度 | {stats['verbosity']:.2f} | {bar(stats['verbosity'])} |",
        f"| 幽默感 | {stats['humor']:.2f} | {bar(stats['humor'])} |",
        f"| 正式度 | {stats['formality']:.2f} | {bar(stats['formality'])} |",
        f"| 主动性 | {stats['proactivity']:.2f} | {bar(stats['proactivity'])} |",
        "",
        f"**亲密度**: {stats['intimacy']:.2f} / 1.0",
        f"**累计互动**: {stats['total_interactions']} 轮",
        f"**更新时间**: {stats['updated_at']}",
    ]
    if stats["user_style_summary"]:
        lines.append("")
        lines.append(f"### 用户风格画像")
        lines.append(f"> {stats['user_style_summary']}")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════
#  记忆可视化
# ═══════════════════════════════════════════════════

def memory_stats():
    """生成记忆统计 Markdown。"""
    memories = _engine.list_memories()
    total = len(memories)
    if total == 0:
        return "暂无记忆数据"

    # 按分类统计
    cat_counts: dict[str, int] = {}
    cat_importance: dict[str, list[float]] = {}
    for m in memories:
        cat = m["category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        cat_importance.setdefault(cat, []).append(m["importance"])

    cat_labels = {
        "identity": "👤 身份", "preference": "💜 偏好",
        "event": "📅 事件", "opinion": "💭 观点",
        "relationship": "💞 关系", "fact": "📋 事实",
        "summary": "📝 摘要",
    }

    lines = [f"### 记忆总览\n**{total}** 条长期记忆\n"]
    lines.append("### 分类分布\n")
    lines.append("| 分类 | 数量 | 平均重要度 |")
    lines.append("|------|------|-----------|")
    for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1]):
        label = cat_labels.get(cat, cat)
        avg_imp = sum(cat_importance[cat]) / len(cat_importance[cat])
        bar = "█" * int(count / total * 20) + "░" * (20 - int(count / total * 20))
        lines.append(f"| {label} | {count} {bar} | {avg_imp:.2f} |")

    # 重要性分布
    high = sum(1 for m in memories if m["importance"] >= 0.8)
    mid = sum(1 for m in memories if 0.5 <= m["importance"] < 0.8)
    low = sum(1 for m in memories if m["importance"] < 0.5)

    lines.append(f"\n### 重要性分布\n")
    lines.append(f"- 🟢 高重要度 (≥0.8): **{high}** 条")
    lines.append(f"- 🟡 中重要度 (0.5~0.8): **{mid}** 条")
    lines.append(f"- ⚪ 低重要度 (<0.5): **{low}** 条")

    # 访问频率
    active = sum(1 for m in memories if m["access_count"] > 0)
    lines.append(f"\n### 活跃度\n")
    lines.append(f"- 被检索命中过: **{active}/{total}** 条")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════
#  对话历史
# ═══════════════════════════════════════════════════

def history_list():
    """列出历史对话。"""
    convs = _engine.list_conversations(limit=15)
    if not convs:
        return "暂无历史对话"
    lines = []
    for c in convs:
        mins = c["minutes_ago"]
        if mins < 60:
            time_str = f"{mins} 分钟前"
        elif mins < 1440:
            time_str = f"{mins // 60} 小时前"
        else:
            time_str = f"{mins // 1440} 天前"
        lines.append(f"- **{c['title']}** — {c['turn_count']} 轮 · {time_str}")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════
#  构建 Gradio 界面
# ═══════════════════════════════════════════════════

with gr.Blocks(
    title="知屿 · 你的记忆伴侣",
) as app:

    gr.Markdown(
        "<h1 class='main-title'>🌊 知屿</h1>"
        "<p class='subtitle'>你的记忆伴侣 · Phase 6</p>"
    )

    with gr.Tabs():
        # ── 聊天 Tab ──
        with gr.Tab("💬 聊天"):
            chatbot = gr.Chatbot(
                height=480,
                avatar_images=(None, "🌊"),
                show_copy_button=True,
            )
            with gr.Row():
                txt_input = gr.Textbox(
                    placeholder="说点什么...",
                    show_label=False,
                    scale=9,
                )
                file_upload = gr.File(
                    label="📎 附件",
                    file_types=[
                        ".txt", ".md", ".csv", ".json", ".py", ".js", ".ts",
                        ".html", ".css", ".xml", ".yaml", ".yml", ".toml",
                        ".ini", ".env", ".sql", ".sh", ".bat", ".log",
                        ".java", ".c", ".cpp", ".go", ".rs", ".swift", ".kt",
                        ".php", ".rb", ".lua", ".pdf", ".docx", ".xlsx",
                    ],
                    file_count="multiple",
                    show_label=False,
                    scale=2,
                )
                send_btn = gr.Button("发送", variant="primary", scale=1)

            with gr.Row():
                new_btn = gr.Button("🔄 新对话", size="sm")
                status_md = gr.Markdown(
                    "记忆加载中...",
                    elem_classes=["subtitle"],
                )

            # 事件绑定
            msg = txt_input.submit(
                chat_stream,
                inputs=[txt_input, chatbot, file_upload],
                outputs=[chatbot],
            ).then(lambda: ("", []), outputs=[txt_input, file_upload])
            send_btn.click(
                chat_stream,
                inputs=[txt_input, chatbot, file_upload],
                outputs=[chatbot],
            ).then(lambda: ("", []), outputs=[txt_input, file_upload])
            new_btn.click(new_chat, outputs=[chatbot, status_md])

        app.load(_bootstrap_web_runtime, outputs=[status_md])

        # ── 记忆管理 Tab ──
        with gr.Tab("🧠 记忆"):
            with gr.Row():
                mem_cat = gr.Dropdown(
                    choices=["", "identity", "preference", "event", "opinion", "relationship", "fact", "summary"],
                    value="",
                    label="按分类过滤",
                    scale=1,
                )
                list_btn = gr.Button("📋 列出记忆", variant="secondary", scale=1)

            mem_output = gr.Markdown()

            with gr.Row():
                search_input = gr.Textbox(
                    placeholder="搜索关键词...",
                    show_label=False,
                    scale=2,
                )
                search_btn = gr.Button("🔍 搜索", scale=1)

            with gr.Row():
                delete_input = gr.Textbox(
                    placeholder="输入编号删除",
                    show_label=False,
                    scale=2,
                )
                delete_btn = gr.Button("🗑️ 删除", variant="stop", scale=1)

            # 编辑行
            with gr.Row():
                edit_idx = gr.Textbox(
                    placeholder="编号",
                    show_label=False,
                    scale=1,
                )
                edit_content = gr.Textbox(
                    placeholder="输入新的记忆内容...",
                    show_label=False,
                    scale=4,
                )
                edit_btn = gr.Button("✏️ 编辑", variant="primary", scale=1)

            list_btn.click(memory_list, inputs=[mem_cat], outputs=[mem_output])
            search_btn.click(memory_search, inputs=[search_input], outputs=[mem_output])
            delete_btn.click(memory_delete, inputs=[delete_input], outputs=[mem_output])
            edit_btn.click(memory_edit, inputs=[edit_idx, edit_content], outputs=[mem_output])

            gr.Markdown("---")
            with gr.Row():
                export_btn = gr.Button("📦 导出记忆", variant="secondary")
                import_btn = gr.Button("📥 导入记忆", variant="secondary")
            io_output = gr.Markdown()

            export_btn.click(memory_export, outputs=[io_output])
            import_btn.click(memory_import, outputs=[io_output])

            gr.Markdown("---")
            gr.Markdown("**🔧 纠错历史**")
            corrections_btn = gr.Button("📜 查看纠错历史", variant="secondary")
            corrections_output = gr.Markdown()
            corrections_btn.click(corrections_list, outputs=[corrections_output])

        # ── 统计 Tab ──
        with gr.Tab("📊 统计"):
            with gr.Row():
                stats_btn = gr.Button("刷新统计", variant="secondary")
                personality_btn = gr.Button("🎭 性格档案", variant="secondary")
            stats_output = gr.Markdown()
            stats_btn.click(memory_stats, outputs=[stats_output])
            personality_btn.click(personality_info, outputs=[stats_output])

        # ── 主动消息 Tab ──
        with gr.Tab("⏰ 主动"):
            gr.Markdown(
                "主动消息控制台。这里可以查看系统状态、手动预览或发送一条主动消息，"
                "以及调整 Web UI 运行时的常用参数。"
            )

            with gr.Row():
                proactive_refresh_btn = gr.Button("刷新面板", variant="secondary")

            proactive_status_md = gr.Markdown(value=proactive_status())
            proactive_queue_md = gr.Markdown(value=proactive_queue())
            proactive_inbox_md = gr.Markdown(value=proactive_inbox())

            gr.Markdown("---")
            gr.Markdown("**手动触发**")
            with gr.Row():
                proactive_trigger = gr.Dropdown(
                    choices=[
                        "manual",
                        "greeting",
                        "stale",
                        "emotion",
                        "milestone",
                        "memory_anniversary",
                        "curiosity",
                        "random_recall",
                        "info_share",
                    ],
                    value="manual",
                    label="触发器",
                    scale=2,
                )
                proactive_dry_run = gr.Checkbox(value=True, label="仅预览不发送", scale=1)
                proactive_send_btn = gr.Button("触发", variant="primary", scale=1)
            proactive_send_output = gr.Markdown()

            gr.Markdown("---")
            gr.Markdown("**运行时配置**")
            with gr.Row():
                proactive_enabled = gr.Checkbox(value=settings.proactive_enabled, label="开启主动消息")
                proactive_daily_limit = gr.Number(value=settings.proactive_daily_llm_limit, label="每日 LLM 上限", precision=0)
                proactive_cooldown = gr.Number(value=settings.proactive_message_cooldown_minutes, label="冷却分钟", precision=0)
            with gr.Row():
                proactive_quiet_start = gr.Slider(0, 23, step=1, value=settings.proactive_quiet_hours_start, label="静默开始小时")
                proactive_quiet_end = gr.Slider(0, 23, step=1, value=settings.proactive_quiet_hours_end, label="静默结束小时")
                proactive_weather_location = gr.Textbox(value=settings.proactive_weather_location, label="天气城市")
            proactive_config_btn = gr.Button("保存配置", variant="primary")
            proactive_config_output = gr.Markdown()

            proactive_refresh_btn.click(
                proactive_dashboard,
                outputs=[proactive_status_md, proactive_queue_md, proactive_inbox_md],
            )
            proactive_send_btn.click(
                proactive_send,
                inputs=[proactive_trigger, proactive_dry_run],
                outputs=[proactive_send_output, proactive_status_md, proactive_queue_md, proactive_inbox_md],
            )
            proactive_config_btn.click(
                proactive_config,
                inputs=[
                    proactive_enabled,
                    proactive_daily_limit,
                    proactive_cooldown,
                    proactive_quiet_start,
                    proactive_quiet_end,
                    proactive_weather_location,
                ],
                outputs=[proactive_config_output, proactive_status_md, proactive_queue_md, proactive_inbox_md],
            )

            app.load(
                _bootstrap_web_runtime,
                inputs=None,
                outputs=[status_md],
                queue=False,
                show_api=False,
            )

        # ── 历史 Tab ──
        with gr.Tab("📜 历史"):
            hist_btn = gr.Button("加载历史", variant="secondary")
            hist_output = gr.Markdown()
            hist_btn.click(history_list, outputs=[hist_output])

        # ── 我们的故事 Tab ──
        with gr.Tab("📖 我们的故事"):
            timeline_btn = gr.Button("📜 生成时间线", variant="secondary")
            timeline_output = gr.Markdown()
            timeline_btn.click(timeline_render, outputs=[timeline_output])

CUSTOM_CSS = """
    .main-title { text-align: center; margin-bottom: 0; }
    .subtitle { text-align: center; color: #888; margin-bottom: 16px; }
    footer { display: none !important; }
"""

# ── 启动 ──
if __name__ == "__main__":
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft(primary_hue="cyan", secondary_hue="purple"),
        css=CUSTOM_CSS,
    )
