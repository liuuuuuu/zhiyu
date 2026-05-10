"""Tool 系统测试。"""

import asyncio
from unittest.mock import MagicMock

import pytest

from tools.base import BaseTool, ToolResult, ToolParameter, ToolRegistry


class _EchoTool(BaseTool):
    """测试用工具：将输入回显。"""
    name = "echo"
    description = "Echo back the input"

    @property
    def parameters_schema(self):
        return [ToolParameter("text", "string", "Text to echo")]

    async def execute(self, text: str = "", **kw):
        return ToolResult(success=True, content=f"echo: {text}")


class TestToolParameter:
    def test_defaults(self):
        p = ToolParameter("name", "string", "desc")
        assert p.name == "name"
        assert p.type == "string"
        assert p.required is True
        assert p.default is None

    def test_optional(self):
        p = ToolParameter("count", "integer", "count", required=False, default=10)
        assert p.required is False
        assert p.default == 10


class TestToolResult:
    def test_success(self):
        r = ToolResult(success=True, content="done")
        assert r.success is True
        assert r.content == "done"
        assert r.error is None

    def test_failure(self):
        r = ToolResult(success=False, error="something broke")
        assert r.success is False
        assert r.error == "something broke"

    def test_metadata(self):
        r = ToolResult(success=True, metadata={"lines": 42})
        assert r.metadata["lines"] == 42


class TestToolRegistry:
    def test_register_and_get(self):
        r = ToolRegistry()
        r.register(_EchoTool())
        assert r.get("echo") is not None
        assert r.get("nonexistent") is None

    def test_get_tool_names(self):
        r = ToolRegistry()
        r.register(_EchoTool())
        assert "echo" in r.get_tool_names()

    def test_execute_success(self):
        r = ToolRegistry()
        r.register(_EchoTool())
        result = asyncio.run(r.execute("echo", text="hello"))
        assert result.success is True
        assert result.content == "echo: hello"

    def test_execute_unknown_tool(self):
        r = ToolRegistry()
        result = asyncio.run(r.execute("nonexistent"))
        assert result.success is False
        assert "not found" in result.error

    def test_to_openai_tool_spec(self):
        r = ToolRegistry()
        r.register(_EchoTool())
        spec = r.get("echo").to_openai_tool_spec()
        assert spec["type"] == "function"
        assert spec["function"]["name"] == "echo"
        assert "text" in spec["function"]["parameters"]["properties"]

    def test_get_tool_specs(self):
        r = ToolRegistry()
        r.register(_EchoTool())
        specs = r.get_tool_specs()
        assert len(specs) == 1
        assert specs[0]["function"]["name"] == "echo"

    def test_list_tools(self):
        r = ToolRegistry()
        r.register(_EchoTool())
        tools = r.list_tools()
        assert len(tools) == 1
        assert isinstance(tools[0], _EchoTool)

    def test_register_many(self):
        r = ToolRegistry()
        r.register_many([_EchoTool()])
        assert len(r.get_tool_names()) == 1


class TestFileParseTool:
    """FileParseTool 测试。"""

    def test_parse_text_file(self, tmp_path):
        from tools.file_tools import FileParseTool

        f = tmp_path / "test.txt"
        f.write_text("hello world", encoding="utf-8")

        tool = FileParseTool()
        result = asyncio.run(tool.execute(file_path=str(f)))
        assert result.success is True
        assert "hello world" in result.content

    def test_file_not_found(self):
        from tools.file_tools import FileParseTool

        tool = FileParseTool()
        result = asyncio.run(tool.execute(file_path="/nonexistent/file.txt"))
        assert result.success is False
        assert "not found" in result.error.lower() or "failed" in result.error.lower()


class TestWebSearchTool:
    """WebSearchTool stub 测试。"""

    def test_returns_not_implemented(self):
        from tools.web_search_tool import WebSearchTool

        tool = WebSearchTool()
        result = asyncio.run(tool.execute(query="test"))
        assert result.success is False
        assert "not yet implemented" in result.error.lower()
