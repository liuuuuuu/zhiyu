"""主动消息模块导出。"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from .manager import ProactiveManager

__all__ = ["ProactiveManager"]


def __getattr__(name: str):
	if name == "ProactiveManager":
		from .manager import ProactiveManager as _ProactiveManager

		return _ProactiveManager
	raise AttributeError(name)
