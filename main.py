"""
知屿 (Zhiyu) CLI 交互主入口

通过 ChatEngine 统一处理对话流水线。
保留 Rich 终端美化、命令系统、信号处理等 CLI 特有功能。
使用 prompt_toolkit 提供交互式命令补全。
"""

import logging
import signal
import sys

# ── 预静音第三方日志（必须在 import chromadb 之前）────
for _early_mute in (
    "httpx", "httpcore", "openai", "urllib3",
    "chromadb", "posthog", "langchain", "tqdm",
):
    logging.getLogger(_early_mute).setLevel(logging.CRITICAL + 1)

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.logging import RichHandler

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import NestedCompleter
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory

from config import settings
from config import get_runtime_db_path
from core.startup_checks import run_startup_checks, format_startup_check_report

# ── 初始化 ──────────────────────────────────────

console = Console()

# ── 交互式补全定义 ──────────────────────────────

# 斜杠命令补全：输入 / 后 Tab 可选
SLASH_COMMANDS = {
    "/quit": "退出程序",
    "/exit": "退出程序",
    "/clear": "清空短期记忆",
    "/stats": "查看记忆统计",
    "/memories": "查看本轮召回记忆",
    "/timeline": "查看关系时间线",
    "/file": "分享文件 (示例: /file report.txt 帮我总结)",
    "/memory": "记忆管理子命令",
    "/help": "显示帮助",
}

# 子命令补全
MEMORY_SUBCOMMANDS = {
    "list": "列出所有记忆（可按分类过滤）",
    "search": "搜索记忆内容（需要关键词）",
    "delete": "删除指定记忆（需要 ID）",
    "edit": "编辑指定记忆（需要 ID）",
    "corrections": "查看纠错历史",
    "help": "显示记忆管理帮助",
}

# 构建 prompt_toolkit 的嵌套补全器
_command_completer = NestedCompleter.from_nested_dict({
    "/quit": {},
    "/exit": {},
    "/clear": {},
    "/stats": {},
    "/memories": {},
    "/timeline": {},
    "/file": None,  # 后面跟自由输入（文件路径），不做补全
    "/help": {},
    "/memory": {
        sub: None for sub in MEMORY_SUBCOMMANDS
    },
})

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(console=console, rich_tracebacks=True)],
)
logger = logging.getLogger("zhiyu")


# ── 全局状态（用于信号处理）─────────────────────

_shutting_down = False


def _signal_handler(sig, frame):
    """处理 Ctrl+C 信号，优雅关闭。"""
    global _shutting_down
    if _shutting_down:
        # 第二次 Ctrl+C，强制退出
        console.print("\n[bold red]强制退出。[/bold red]")
        sys.exit(1)
    _shutting_down = True
    console.print("\n[yellow]正在安全关闭（等待记忆写入完成）...[/yellow]")


# ── 欢迎界面 ────────────────────────────────────


def _show_welcome() -> None:
    """显示启动欢迎界面。"""
    welcome_text = Text()
    welcome_text.append("知屿", style="bold cyan")
    welcome_text.append(" · ", style="dim")
    welcome_text.append("你的记忆伴侣", style="italic")

    panel = Panel(
        welcome_text,
        subtitle="[dim]Phase 10 — 文件阅读[/dim]",
        border_style="cyan",
        padding=(1, 2),
    )
    console.print()
    console.print(panel)
    console.print(
        "[dim]命令: "
        "[bold]/quit[/bold] 退出 · "
        "[bold]/stats[/bold] 统计 · "
        "[bold]/clear[/bold] 清空 · "
        "[bold]/memory[/bold] 管理记忆 · "
        "[bold]/memories[/bold] 本轮召回 · "
        "[bold]/timeline[/bold] 我们的故事 · "
        "[bold]/file path[/bold] 分享文件 · "
        "[bold]/help[/bold] 帮助[/dim]"
    )
    console.print("[dim]输入 [bold]/[/bold] 按 [bold]Tab[/bold] 可查看所有命令[/dim]")
    console.print()


# ── 记忆管理命令 ────────────────────────────────


def _handle_memory_command(args: str, engine) -> bool:
    """处理 /memory 子命令。"""
    parts = args.strip().split(maxsplit=1)
    if not parts:
        _memory_help()
        return True

    cmd = parts[0].lower()
    rest = parts[1] if len(parts) > 1 else ""

    if cmd == "list":
        _memory_list(engine, rest)
    elif cmd == "search":
        _memory_search(engine, rest)
    elif cmd == "delete":
        _memory_delete(engine, rest.strip())
    elif cmd == "edit":
        _memory_edit(engine, rest.strip())
    elif cmd == "corrections":
        _memory_corrections(engine)
    elif cmd == "help":
        _memory_help()
    else:
        console.print(f"[yellow]未知子命令: {cmd}[/yellow]")
        _memory_help()
    return True


def _memory_help() -> None:
    """显示记忆管理帮助。"""
    console.print("\n[bold cyan]记忆管理命令[/bold cyan]")
    console.print("  [bold]/memory list [分类][/bold]    列出所有记忆（可按分类过滤）")
    console.print("  [bold]/memory search 关键词[/bold]  搜索记忆内容")
    console.print("  [bold]/memory delete ID[/bold]      删除指定记忆")
    console.print("  [bold]/memory edit ID[/bold]        编辑指定记忆")
    console.print("  [bold]/memory corrections[/bold]    查看纠错历史")
    console.print("  [bold]/memory help[/bold]           显示此帮助")
    console.print("\n[dim]可选分类: identity, preference, event, opinion, relationship, fact[/dim]")
    console.print()


def _memory_list(engine, category: str) -> None:
    """列出所有记忆。"""
    memories = engine.list_memories(category.strip() if category.strip() else None)

    if not memories:
        console.print("[dim]没有找到记忆[/dim]\n")
        return

    table = Table(title=f"长期记忆 ({len(memories)} 条)", show_lines=True)
    table.add_column("#", style="dim", width=4)
    table.add_column("分类", width=12)
    table.add_column("内容", max_width=50)
    table.add_column("重要性", width=7, justify="center")
    table.add_column("访问", width=5, justify="center")
    table.add_column("天数前", width=6, justify="center")

    cat_colors = {
        "identity": "bold cyan",
        "preference": "bold green",
        "event": "bold yellow",
        "opinion": "bold magenta",
        "relationship": "bold red",
        "fact": "white",
        "summary": "dim",
    }

    for i, mem in enumerate(memories, 1):
        cat = mem["category"]
        cat_style = cat_colors.get(cat, "white")
        content = mem["content"]
        if len(content) > 47:
            content = content[:44] + "..."

        importance = f"{mem['importance']:.1f}"
        if mem["importance"] >= 0.8:
            importance_style = "bold green"
        elif mem["importance"] >= 0.5:
            importance_style = "yellow"
        else:
            importance_style = "dim"

        days = f"{mem['days_since_access']:.0f}d"

        table.add_row(
            str(i),
            f"[{cat_style}]{cat}[/{cat_style}]",
            content,
            f"[{importance_style}]{importance}[/{importance_style}]",
            str(mem["access_count"]),
            days,
        )

    console.print(table)
    console.print(f"[dim]提示: 使用 /memory delete <ID> 可删除记忆[/dim]\n")


def _memory_search(engine, keyword: str) -> None:
    """搜索记忆。"""
    if not keyword:
        console.print("[yellow]请提供搜索关键词: /memory search 关键词[/yellow]\n")
        return

    matched = engine.search_memories(keyword)

    if not matched:
        console.print(f"[dim]没有找到包含「{keyword}」的记忆[/dim]\n")
        return

    console.print(f"\n[bold cyan]搜索结果[/bold cyan] ([dim]关键词: {keyword}[/dim])\n")
    for i, mem in enumerate(matched, 1):
        console.print(
            f"  [dim]{i}.[/dim] [{mem['category']}] {mem['content'][:80]}"
        )
    console.print(f"\n[dim]共 {len(matched)} 条匹配[/dim]\n")


def _memory_delete(engine, memory_id: str) -> None:
    """删除指定记忆。"""
    if not memory_id:
        console.print("[yellow]请提供记忆 ID: /memory delete <ID>[/yellow]\n")
        return

    all_memories = engine.list_memories()

    target = None
    for m in all_memories:
        if m["id"] == memory_id or m["id"].startswith(memory_id):
            target = m
            break

    if not target and memory_id.isdigit():
        idx = int(memory_id) - 1
        if 0 <= idx < len(all_memories):
            target = all_memories[idx]

    if not target:
        console.print(f"[yellow]未找到记忆: {memory_id}[/yellow]\n")
        return

    console.print(
        f"[yellow]确定要删除这条记忆吗？[/yellow]\n"
        f"  [dim]内容: {target['content'][:60]}[/dim]"
    )
    try:
        confirm = console.input("  [bold]确认删除？(y/N): [/bold]").strip().lower()
    except EOFError:
        return

    if confirm != "y":
        console.print("[dim]已取消[/dim]\n")
        return

    success = engine.delete_memory(target["id"])
    if success:
        console.print("[green]记忆已删除[/green]\n")
    else:
        console.print("[red]删除失败[/red]\n")


def _memory_edit(engine, memory_id: str) -> None:
    """交互式编辑指定记忆。"""
    if not memory_id:
        console.print("[yellow]请提供记忆 ID: /memory edit <ID>[/yellow]\n")
        return

    all_memories = engine.list_memories()

    target = None
    for m in all_memories:
        if m["id"] == memory_id or m["id"].startswith(memory_id):
            target = m
            break

    if not target and memory_id.isdigit():
        idx = int(memory_id) - 1
        if 0 <= idx < len(all_memories):
            target = all_memories[idx]

    if not target:
        console.print(f"[yellow]未找到记忆: {memory_id}[/yellow]\n")
        return

    console.print(
        f"[bold cyan]编辑记忆[/bold cyan]\n"
        f"  [dim]当前内容:[/dim] {target['content'][:100]}"
    )
    try:
        new_content = console.input("  [bold]新内容 (留空取消): [/bold]").strip()
    except EOFError:
        return

    if not new_content:
        console.print("[dim]已取消[/dim]\n")
        return

    success = engine.update_memory(target["id"], new_content)
    if success:
        console.print("[green]记忆已更新[/green]\n")
    else:
        console.print("[red]更新失败[/red]\n")


def _memory_corrections(engine) -> None:
    """查看纠错历史。"""
    corrections = engine.list_corrections()

    if not corrections:
        console.print("[dim]暂无纠错记录[/dim]\n")
        return

    table = Table(title=f"纠错历史 ({len(corrections)} 条)", show_lines=True)
    table.add_column("#", style="dim", width=4)
    table.add_column("时间", width=18)
    table.add_column("记忆ID", width=10)
    table.add_column("原内容", max_width=30)
    table.add_column("新内容", max_width=30)
    table.add_column("来源", width=12)

    for i, c in enumerate(corrections, 1):
        from datetime import datetime
        time_str = datetime.fromtimestamp(c.get("corrected_at", 0)).strftime("%m-%d %H:%M")
        old = c.get("old_content", "")[:30]
        new = c.get("new_content", "")[:30]
        mid = c.get("memory_id", "")[:8]
        src = c.get("source", "")
        table.add_row(str(i), time_str, mid, old, new, src)

    console.print(table)
    console.print()


def _handle_timeline_command(engine) -> None:
    """处理 /timeline 命令。"""
    try:
        from core.timeline import RelationshipTimeline
        from memory.models import get_engine
        from config import get_runtime_db_path

        db_engine = get_engine(get_runtime_db_path())
        tl = RelationshipTimeline(db_engine, user_id=engine._user_id)
        md = tl.format_timeline_markdown()

        if "暂无" in md:
            console.print("[dim]暂无时间线记录，多聊几轮再来看看吧[/dim]\n")
        else:
            # 使用 Rich 渲染 Markdown
            from rich.markdown import Markdown
            console.print(Markdown(md))
    except Exception as e:
        console.print(f"[red]时间线生成失败: {e}[/red]\n")


def _handle_file_command(args: str, engine) -> None:
    """处理 /file <路径> 命令 — 读取文件内容并进入对话模式。

    支持带空格的路径（用引号包裹）：
      /file "C:\\Users\\xxx\\我的文档.txt" 帮我总结
      /file report.txt 也可以不带引号

    如果没有引号但路径含空格，会自动尝试智能拼接。
    """
    import shlex
    from pathlib import Path

    # 第一步：用 shlex 处理引号
    try:
        tokens = shlex.split(args.strip())
    except ValueError:
        tokens = args.strip().split()

    file_paths: list[str] = []
    message_parts: list[str] = []

    # 第二步：逐 token 检查是否为文件
    for token in tokens:
        p = Path(token)
        if p.exists() and p.is_file():
            file_paths.append(str(p))
        else:
            message_parts.append(token)

    # 第三步：如果没找到文件，尝试智能拼接（从左到右贪心匹配）
    if not file_paths and tokens:
        combined = ""
        used_indices: set[int] = set()
        for i, token in enumerate(tokens):
            candidate = f"{combined} {token}".strip() if combined else token
            p = Path(candidate)
            if p.exists() and p.is_file():
                file_paths.append(str(p))
                # 标记已使用的 token
                if combined:
                    start = len(combined.split())
                    for j in range(i - start, i + 1):
                        used_indices.add(j)
                else:
                    used_indices.add(i)
                combined = ""
            else:
                combined = candidate
        # 未使用的 token 作为消息
        message_parts = [t for i, t in enumerate(tokens) if i not in used_indices]

    if not file_paths:
        console.print("[yellow]用法: /file <文件路径> [附加消息]\n"
                       "  示例: /file report.txt 帮我总结一下\n"
                       "  带空格: /file \"C:\\我的文档.txt\" 帮我看看\n"
                       "  支持: .txt .md .csv .json .py .pdf .docx .xlsx 等[/yellow]\n")
        return

    # 解析文件
    from core.file_parser import parse_file
    from config import settings

    parsed_files = []
    for fp in file_paths:
        parsed = parse_file(Path(fp), max_chars=settings.file_content_max_chars)
        if parsed:
            parsed_files.append(parsed)
            console.print(f"  [green]📎 {parsed.filename}[/green] ({parsed.char_count} 字符)"
                          + (" [dim](已截断)[/dim]" if parsed.truncated else ""))
        else:
            console.print(f"  [red]✗ 无法解析: {fp}[/red]")

    if not parsed_files:
        console.print("[red]没有可读的文件[/red]\n")
        return

    # 构造消息
    user_msg = " ".join(message_parts) if message_parts else "请帮我看看这些文件"
    file_names = ", ".join(pf.filename for pf in parsed_files)
    full_msg = f"[分享文件: {file_names}]\n{user_msg}"

    console.print(f"\n[cyan]你[/cyan]: [dim]{file_names}[/dim] {user_msg}")
    console.print("[cyan]知屿[/cyan]: ", end="")

    # 调用引擎对话
    reply = ""
    try:
        for chunk in engine.chat_stream(full_msg, file_paths=file_paths):
            console.print(chunk, end="", highlight=False)
            reply += chunk
        console.print("\n")
    except Exception as e:
        console.print(f"\n[red]生成失败: {e}[/red]\n")


def _show_command_help() -> None:
    """显示所有可用命令的帮助信息。"""
    console.print("\n[bold cyan]可用命令[/bold cyan]\n")
    for cmd, desc in SLASH_COMMANDS.items():
        console.print(f"  [bold]{cmd:<12}[/bold] {desc}")

    if MEMORY_SUBCOMMANDS:
        console.print(f"\n[bold cyan]/memory 子命令[/bold cyan]\n")
        for sub, desc in MEMORY_SUBCOMMANDS.items():
            console.print(f"  [bold]  {sub:<12}[/bold] {desc}")
    console.print()


def main() -> None:
    """知屿 CLI 主入口。"""
    global _shutting_down

    # 注册信号处理
    signal.signal(signal.SIGINT, _signal_handler)

    # ── 启动序列 ──
    console.print("[dim]正在启动知屿...[/dim]")

    # 1. 启动前配置自检
    check = run_startup_checks(settings, mode="cli")
    report = format_startup_check_report(check)

    if check.warnings:
        console.print(f"[yellow]{report}[/yellow]")

    if not check.ok:
        console.print(
            Panel(
                report,
                title="配置错误",
                border_style="red",
            )
        )
        sys.exit(1)

    # 2. 确保数据目录和数据库存在
    settings.ensure_data_dirs()
    from memory.models import init_db
    init_db(get_runtime_db_path())

    # 3. 构建引擎（通过容器）
    from core.services import create_default_container
    _container = create_default_container(settings)
    engine = _container.resolve("engine", user_id="default")

    # 4. 显示欢迎界面
    console.clear()
    _show_welcome()

    # 5. 启动时执行遗忘衰减
    removed = engine.run_forget_decay()
    if removed > 0:
        console.print(f"[dim]记忆清理：淘汰 {removed} 条过期记忆[/dim]")

    console.print(f"[dim]已加载 [bold]{engine._long_term.total_count}[/bold] 条长期记忆[/dim]\n")

    # 6.5 启动 Embedding 健康检查
    engine._embedding_guard.start_background_check()
    if engine._embedding_guard.is_degraded:
        console.print(f"[yellow][记忆检索: {engine._embedding_guard.level_label}][/yellow]\n")

    # 7. 主动消息检测
    from core.scheduler import ProactiveMessenger
    messenger = ProactiveMessenger(
        engine._personality,
        engine._long_term,
        graph=engine._graph,
        emotion_tracker=engine._emotion_tracker,
        llm_client=engine._llm,
    )
    proactive_ctx = messenger.get_proactive_context()
    if proactive_ctx and messenger._pending_proactive_display:
        msg = messenger._pending_proactive_display
        console.print(f"[dim italic]💭 {msg['content']}[/dim italic]")
        console.print(f"[dim]（{msg['reason']}）[/dim]\n")
        messenger._pending_proactive_display = None

    # ── 对话循环（优先使用 prompt_toolkit，降级到 input）──
    _use_simple_input = False
    session = None
    
    try:
        session = PromptSession(
            completer=_command_completer,
            history=InMemoryHistory(),
            auto_suggest=AutoSuggestFromHistory(),
            enable_history_search=True,
            multiline=False,
            wrap_lines=True,
            complete_while_typing=True,
        )
    except Exception as e:
        console.print(f"[yellow]提示: 使用简单输入模式 ({e})[/yellow]")
        _use_simple_input = True

    while not _shutting_down:
        try:
            if _use_simple_input:
                user_input = input("你: ").strip()
            else:
                _user_prompt = HTML("<ansicyan>你</ansicyan>: ")
                user_input = session.prompt(_user_prompt).strip()
        except (EOFError, KeyboardInterrupt):
            _shutting_down = True
            break

        if not user_input:
            continue

        # ── 命令处理 ──
        cmd_lower = user_input.lower()

        if cmd_lower in ("/quit", "/exit", "/q"):
            _shutting_down = True
            break

        if cmd_lower in ("/help", "/h", "/?"):
            _show_command_help()
            continue

        if cmd_lower == "/stats":
            stats = engine.get_memory_stats()
            console.print(f"\n[bold cyan]记忆系统状态[/bold cyan]")
            console.print(f"  长期记忆总数: [bold]{stats.get('total', 0)}[/bold] 条")
            console.print(f"  本轮对话轮数: [bold]{engine._round_count}[/bold] 轮")
            console.print()
            continue

        if cmd_lower == "/memories":
            recalled = engine._last_recalled
            if not recalled:
                console.print("[dim]上一轮对话未召回任何长期记忆[/dim]\n")
            else:
                table = Table(title=f"本轮召回记忆 ({len(recalled)} 条)", show_lines=True)
                table.add_column("来源", width=8)
                table.add_column("分类", width=10)
                table.add_column("内容摘要", max_width=50)
                table.add_column("得分", width=6, justify="right")
                for rm in recalled:
                    table.add_row(
                        rm.source,
                        rm.category,
                        rm.content_preview,
                        f"{rm.score:.2f}",
                    )
                console.print(table)
                console.print()
            continue

        if cmd_lower == "/clear":
            engine._short_term.clear()
            engine._round_count = 0
            console.print("[dim]短期记忆已清空[/dim]\n")
            continue

        if cmd_lower.startswith("/memory"):
            args = user_input[7:]
            _handle_memory_command(args, engine)
            continue

        if cmd_lower.startswith("/timeline"):
            _handle_timeline_command(engine)
            continue

        if cmd_lower.startswith("/file "):
            _handle_file_command(user_input[6:], engine)
            continue

        # ── 核心对话流程（委托给引擎）──
        try:
            # 降级状态提示
            guard = engine._embedding_guard
            if guard.is_degraded:
                console.print(
                    f"[dim][记忆检索: {guard.level_label}][/dim] ",
                    end="",
                )
            console.print("[bold magenta]知屿[/bold magenta]: ", end="")
            reply = ""
            for chunk in engine.chat_stream(user_input):
                console.print(chunk, end="", highlight=False)
                reply += chunk
            console.print()
        except Exception as e:
            console.print(f"\n[bold red]生成回复失败: {e}[/bold red]\n")
            continue

    # ── 退出序列 ──
    console.print("[dim]\n正在保存记忆...[/dim]")
    engine.shutdown()
    console.print("[bold cyan]再见。下次见。[/bold cyan]")
    console.print()


if __name__ == "__main__":
    main()
