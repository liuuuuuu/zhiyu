"""知屿启动前配置自检。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from config import Settings, get_runtime_db_path


@dataclass
class StartupCheckResult:
    """启动自检结果。"""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def run_startup_checks(settings: Settings, mode: str) -> StartupCheckResult:
    """执行启动前配置检查。"""
    result = StartupCheckResult()

    # 对话模型 key 必须存在
    if not settings.deepseek_api_key.strip():
        result.errors.append(
            "未检测到 DEEPSEEK_API_KEY，请在 .env 中配置后再启动。"
        )

    # Embedding 端点必须显式配置，且不能指向 DeepSeek 对话地址
    emb_url = settings.embedding_base_url.strip()
    if not emb_url:
        result.errors.append(
            "未配置 EMBEDDING_BASE_URL。请配置独立的 Embedding 服务地址。"
        )
    elif emb_url == settings.base_url and "deepseek" in emb_url.lower():
        result.errors.append(
            "EMBEDDING_BASE_URL 指向了 DeepSeek 对话接口，请改为 Embedding 服务地址。"
        )

    # API 模式建议开启访问令牌
    if mode == "api" and not settings.api_access_token.strip():
        result.warnings.append(
            "API_ACCESS_TOKEN 未配置，当前 API 无鉴权保护。"
        )

    # 检查运行时数据库目录可创建
    try:
        db_dir = Path(get_runtime_db_path()).parent
        db_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        result.errors.append(f"数据库目录不可写: {e}")

    # 检查 Chroma 持久化目录可创建
    try:
        chroma_dir = Path(settings.chroma_persist_dir)
        chroma_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        result.errors.append(f"Chroma 持久化目录不可写: {e}")

    return result


def format_startup_check_report(result: StartupCheckResult) -> str:
    """将启动检查结果格式化为可读报告。"""
    lines: list[str] = []

    if result.errors:
        lines.append("启动检查未通过：")
        lines.extend(f"- [错误] {item}" for item in result.errors)

    if result.warnings:
        if lines:
            lines.append("")
        lines.append("启动检查警告：")
        lines.extend(f"- [警告] {item}" for item in result.warnings)

    if not lines:
        return "启动检查通过。"

    return "\n".join(lines)
