"""
轻量级依赖注入容器

支持三种生命周期：singleton / factory / per_user。
不依赖任何外部 DI 框架，为未来 Rust 迁移保持简洁。
"""

from __future__ import annotations

import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)


class ServiceDefinition:
    """服务定义：描述如何创建一个服务实例。

    Attributes:
        factory: 工厂函数，签名为 (container, user_id?) -> instance。
        lifetime: 生命周期类型。
        dependencies: 依赖的服务名称列表（文档用途，运行时未强制）。
    """

    __slots__ = ("factory", "lifetime", "instance", "dependencies")

    def __init__(
        self,
        factory: Callable,
        lifetime: str = "singleton",
        dependencies: list[str] | None = None,
    ):
        self.factory = factory
        self.lifetime = lifetime  # "singleton" | "factory" | "per_user"
        self.instance: Any = None  # singleton 缓存
        self.dependencies: list[str] = dependencies or []


class ServiceContainer:
    """轻量级 DI 容器。

    生命周期：
    - singleton: 首次 resolve 时创建并缓存，全局共享。
    - factory: 每次 resolve 都创建新实例。
    - per_user: 按 user_id 缓存实例，同一用户复用。

    Usage:
        container = ServiceContainer()
        container.register("llm", ServiceDefinition(
            factory=lambda c: LLMClient(c.resolve("provider")),
        ))
        container.register("engine", ServiceDefinition(
            factory=lambda c, uid=None: ChatEngine(..., user_id=uid),
            lifetime="per_user",
        ))
        engine = container.resolve("engine", user_id="alice")
    """

    def __init__(self):
        self._definitions: dict[str, ServiceDefinition] = {}
        self._per_user: dict[str, dict[str, Any]] = {}

    def register(self, name: str, definition: ServiceDefinition) -> None:
        """注册一个服务定义。

        Args:
            name: 服务名称。
            definition: ServiceDefinition 实例。
        """
        if name in self._definitions:
            logger.warning("服务 '%s' 被覆盖注册", name)
        self._definitions[name] = definition

    def resolve(self, name: str, user_id: str | None = None) -> Any:
        """解析并返回服务实例。

        Args:
            name: 服务名称。
            user_id: per_user 生命周期必需的用户标识。

        Returns:
            服务实例。

        Raises:
            KeyError: 如果服务未注册。
            ValueError: 如果 per_user 服务未提供 user_id。
        """
        if name not in self._definitions:
            raise KeyError(f"服务 '{name}' 未注册。可用: {list(self._definitions)}")

        definition = self._definitions[name]

        if definition.lifetime == "singleton":
            if definition.instance is None:
                definition.instance = definition.factory(self)
            return definition.instance

        elif definition.lifetime == "per_user":
            if user_id is None:
                raise ValueError(
                    f"服务 '{name}' 需要 user_id（per_user 生命周期）"
                )
            per_user = self._per_user.setdefault(name, {})
            if user_id not in per_user:
                per_user[user_id] = definition.factory(self, user_id)
            return per_user[user_id]

        elif definition.lifetime == "factory":
            return definition.factory(self)

        raise ValueError(f"未知的生命周期类型: '{definition.lifetime}'")

    def reset_user(self, user_id: str) -> None:
        """清除指定用户的所有 per_user 实例（如会话结束时使用）。

        Args:
            user_id: 用户标识。
        """
        for service_name in self._per_user:
            self._per_user[service_name].pop(user_id, None)

    def list_services(self) -> list[dict]:
        """列出所有已注册的服务及其生命周期。"""
        return [
            {"name": name, "lifetime": d.lifetime}
            for name, d in self._definitions.items()
        ]
