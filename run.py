"""
知屿 (Zhiyu) 统一启动入口

用法：
    python run.py           # CLI 终端模式
    python run.py --web     # Web 界面模式（Gradio）
    python run.py --api     # API 服务模式（FastAPI）
    python run.py -w        # Web 简写
    python run.py -a        # API 简写
    python run.py -web      # 常见误写，兼容为 --web
    python run.py -api      # 常见误写，兼容为 --api
"""

import os
import sys
from pathlib import Path

from config import settings
from core.startup_checks import run_startup_checks, format_startup_check_report

_PROJECT_ROOT = Path(__file__).resolve().parent
_PROJECT_VENV_PYTHON = _PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"


def _normalize_args(args: list[str]) -> list[str]:
    """规范化启动参数，兼容常见误写。"""
    normalized: list[str] = []
    for arg in args:
        if arg == "-web":
            normalized.append("--web")
        elif arg == "-api":
            normalized.append("--api")
        else:
            normalized.append(arg)
    return normalized


def _maybe_switch_to_project_venv(args: list[str]) -> None:
    """如果项目虚拟环境存在且当前解释器不是它，则重启到项目 venv。
    
    默认跳过虚拟环境切换，使用当前环境运行。
    设置环境变量 ZHIYU_FORCE_VENV=1 可强制使用项目虚拟环境。
    """
    if os.environ.get("ZHIYU_FORCE_VENV") != "1":
        return

    target = _PROJECT_VENV_PYTHON
    if not target.exists():
        return

    try:
        current = Path(sys.executable).resolve()
        target_resolved = target.resolve()
    except OSError:
        return

    if current == target_resolved:
        return

    print("正在切换到项目虚拟环境...", flush=True)
    script_path = str((_PROJECT_ROOT / "run.py").resolve())
    os.execv(str(target_resolved), [str(target_resolved), script_path, *args])


def _preflight_or_exit(mode: str) -> None:
    """运行启动前自检并在失败时退出。"""
    result = run_startup_checks(settings, mode=mode)
    report = format_startup_check_report(result)

    if result.warnings:
        print(report)

    if not result.ok:
        print(report)
        raise SystemExit(1)


def main() -> None:
    args = _normalize_args(sys.argv[1:])
    _maybe_switch_to_project_venv(args)

    if "--api" in args or "-a" in args:
        _preflight_or_exit("api")
        import uvicorn
        uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
    elif "--web" in args or "-w" in args:
        _preflight_or_exit("web")
        from web import app

        app.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            inbrowser=True,
        )
    else:
        from main import main as cli_main
        cli_main()


if __name__ == "__main__":
    main()
