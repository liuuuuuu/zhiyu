"""DI 容器测试。"""

import pytest

from core.container import ServiceContainer, ServiceDefinition


class TestServiceContainer:
    """ServiceContainer 基本功能。"""

    def test_register_and_resolve_singleton(self):
        c = ServiceContainer()
        c.register("val", ServiceDefinition(lambda _c: "shared"))

        assert c.resolve("val") == "shared"
        assert c.resolve("val") == "shared"  # same instance

    def test_factory_lifecycle(self):
        c = ServiceContainer()
        c.register("obj", ServiceDefinition(lambda _c: object(), lifetime="factory"))

        a = c.resolve("obj")
        b = c.resolve("obj")
        assert a is not b  # different instances

    def test_per_user_lifecycle(self):
        c = ServiceContainer()
        c.register("user_svc", ServiceDefinition(
            lambda c, uid=None: f"svc_{uid}", lifetime="per_user",
        ))

        assert c.resolve("user_svc", user_id="alice") == "svc_alice"
        assert c.resolve("user_svc", user_id="bob") == "svc_bob"
        # same user returns cached
        assert c.resolve("user_svc", user_id="alice") == "svc_alice"

    def test_per_user_requires_user_id(self):
        c = ServiceContainer()
        c.register("user_svc", ServiceDefinition(
            lambda c, uid=None: uid, lifetime="per_user",
        ))
        with pytest.raises(ValueError, match="user_id"):
            c.resolve("user_svc")

    def test_reset_user(self):
        c = ServiceContainer()
        c.register("user_svc", ServiceDefinition(
            lambda c, uid=None: f"svc_{uid}", lifetime="per_user",
        ))

        c.resolve("user_svc", user_id="alice")
        c.reset_user("alice")
        # After reset, creates new instance
        assert c.resolve("user_svc", user_id="alice") == "svc_alice"

    def test_unregistered_service(self):
        c = ServiceContainer()
        with pytest.raises(KeyError, match="unknown"):
            c.resolve("unknown")

    def test_list_services(self):
        c = ServiceContainer()
        c.register("a", ServiceDefinition(lambda _c: 1))
        c.register("b", ServiceDefinition(lambda _c: 2, lifetime="factory"))

        svcs = c.list_services()
        names = [s["name"] for s in svcs]
        assert "a" in names
        assert "b" in names

    def test_unknown_lifetime(self):
        c = ServiceContainer()
        c.register("bad", ServiceDefinition(lambda _c: 1, lifetime="invalid"))
        with pytest.raises(ValueError):
            c.resolve("bad")


class TestCreateDefaultContainer:
    """默认服务注册集成测试。"""

    def test_all_services_registered(self, mock_settings):
        from core.services import create_default_container

        c = create_default_container(mock_settings)
        svcs = [s["name"] for s in c.list_services()]

        # 验证核心服务均已注册
        assert "settings" in svcs
        assert "provider" in svcs
        assert "llm_client" in svcs
        assert "tool_registry" in svcs
        assert "memory_config" in svcs
        assert "llm_config" in svcs
        assert "file_config" in svcs
        assert "proactive_config" in svcs
        assert "engine" in svcs

    def test_tool_registry_has_tools(self, mock_settings):
        from core.services import create_default_container

        c = create_default_container(mock_settings)
        registry = c.resolve("tool_registry")
        names = registry.get_tool_names()
        assert "file_parse" in names
        assert "file_search" in names
        assert "web_search" in names
