# -*- coding: utf-8 -*-

import time
from unittest.mock import MagicMock, patch

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

class TestStartupChecks:
    """启动前配置自检测试。"""

    def test_missing_required_config(self):
        from config import Settings
        from core.startup_checks import run_startup_checks

        settings = Settings(
            deepseek_api_key="",
            embedding_base_url="",
        )
        result = run_startup_checks(settings, mode="cli")

        assert result.ok is False
        assert any("DEEPSEEK_API_KEY" in item for item in result.errors)
        assert any("EMBEDDING_BASE_URL" in item for item in result.errors)

    def test_api_mode_warns_without_token(self):
        from config import Settings
        from core.startup_checks import run_startup_checks

        settings = Settings(
            deepseek_api_key="test-key",
            embedding_base_url="https://api.siliconflow.cn/v1",
            api_access_token="",
        )
        result = run_startup_checks(settings, mode="api")

        assert result.ok is True
        assert any("API_ACCESS_TOKEN" in item for item in result.warnings)

    def test_check_passes_with_complete_config(self):
        from config import Settings
        from core.startup_checks import run_startup_checks

        settings = Settings(
            deepseek_api_key="test-key",
            embedding_base_url="https://api.siliconflow.cn/v1",
            api_access_token="token",
        )
        result = run_startup_checks(settings, mode="api")

        assert result.ok is True
        assert result.errors == []

    def test_format_startup_check_report(self):
        from core.startup_checks import StartupCheckResult, format_startup_check_report

        result = StartupCheckResult(
            errors=["错误A"],
            warnings=["警告B"],
        )
        report = format_startup_check_report(result)
        assert "启动检查未通过" in report
        assert "错误A" in report
        assert "警告B" in report

class TestRunPreflight:
    """run.py 启动预检测试。"""

    def test_preflight_exit_on_error(self, monkeypatch):
        import run
        from core.startup_checks import StartupCheckResult

        monkeypatch.setattr(
            run,
            "run_startup_checks",
            lambda settings, mode: StartupCheckResult(errors=["bad"], warnings=[]),
        )

        with pytest.raises(SystemExit):
            run._preflight_or_exit("api")

    def test_normalize_args_accepts_common_miswrites(self):
        import run

        assert run._normalize_args(["-web"]) == ["--web"]
        assert run._normalize_args(["-api"]) == ["--api"]
        assert run._normalize_args(["-w", "-a", "--help"]) == ["-w", "-a", "--help"]

    def test_maybe_switches_to_project_venv(self, monkeypatch, tmp_path):
        import run

        fake_project_python = tmp_path / ".venv" / "Scripts" / "python.exe"
        fake_project_python.parent.mkdir(parents=True)
        fake_project_python.write_text("", encoding="utf-8")

        fake_current_python = tmp_path / "conda" / "python.exe"
        fake_current_python.parent.mkdir(parents=True)
        fake_current_python.write_text("", encoding="utf-8")

        called: dict[str, object] = {}

        def _fake_execv(executable: str, argv: list[str]) -> None:
            called["executable"] = executable
            called["argv"] = argv

        monkeypatch.setenv("ZHIYU_FORCE_VENV", "1")
        monkeypatch.setattr(run, "_PROJECT_VENV_PYTHON", fake_project_python)
        monkeypatch.setattr(run.sys, "executable", str(fake_current_python))
        monkeypatch.setattr(run.os, "execv", _fake_execv)

        run._maybe_switch_to_project_venv(["--web"])

        assert called["executable"] == str(fake_project_python.resolve())
        assert called["argv"] == [
            str(fake_project_python.resolve()),
            str((run._PROJECT_ROOT / "run.py").resolve()),
            "--web",
        ]
