"""
Tool 系统基础定义

BaseTool: 所有工具的抽象基类
ToolParameter: 工具参数定义
ToolResult: 工具执行结果
ToolRegistry: 工具注册与发现
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


# ── 数据类 ─────────────────────────────────────────


@dataclass
class ToolParameter:
    """工具参数定义。

    Attributes:
        name: 参数名称。
        type: JSON Schema 类型 (string/integer/boolean/object/array)。
        description: 参数说明。
        required: 是否必填。
        default: 默认值。
    """

    name: str
    type: str = "string"
    description: str = ""
    required: bool = True
    default: Any = None


@dataclass
class ToolResult:
    """工具执行结果。

    Attributes:
        success: 是否成功。
        content: 结果文本内容。
        error: 错误信息（仅在 success=False 时有值）。
        metadata: 附加元数据（如文件路径、行数等）。
    """

    success: bool
    content: str = ""
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ── BaseTool ───────────────────────────────────────


class BaseTool(ABC):
    """工具抽象基类。

    每个工具有一个唯一名称、描述和参数模式。
    兼容 OpenAI function-calling 和 MCP。

    Usage:
        class MyTool(BaseTool):
            name = "my_tool"
            description = "Does something useful"

            @property
            def parameters_schema(self):
                return [ToolParameter("input", "string", "The input text")]

            async def execute(self, **kwargs) -> ToolResult:
                return ToolResult(success=True, content=kwargs["input"].upper())
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """唯一工具标识符。"""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """人类可读的工具说明（供 LLM 理解）。"""
        ...

    @property
    @abstractmethod
    def parameters_schema(self) -> list[ToolParameter]:
        """工具接受的参数列表。"""
        ...

    @abstractmethod
    async def execute(self, **kwargs) -> ToolResult:
        """执行工具逻辑。

        Args:
            **kwargs: 与 parameters_schema 对应的参数。

        Returns:
            ToolResult 包含执行结果。
        """
        ...

    def to_openai_tool_spec(self) -> dict:
        """转换为 OpenAI function-calling JSON Schema 格式。

        Returns:
            OpenAI tool 规范字典。
        """
        properties = {}
        required = []

        for param in self.parameters_schema:
            prop = {"type": param.type, "description": param.description}
            if param.default is not None:
                prop["default"] = param.default
            properties[param.name] = prop
            if param.required:
                required.append(param.name)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }

    def __repr__(self) -> str:
        return f"<Tool:{self.name}>"


# ── ToolRegistry ───────────────────────────────────


class ToolRegistry:
    """工具注册表：发现和管理所有可用工具。

    Usage:
        registry = ToolRegistry()
        registry.register(FileParseTool())
        result = await registry.execute("file_parse", file_path="/path/to/file.pdf")
    """

    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """注册一个工具。

        Args:
            tool: BaseTool 实例。

        Raises:
            ValueError: 如果同名工具已注册。
        """
        if tool.name in self._tools:
            logger.warning("工具 '%s' 被覆盖注册", tool.name)
        self._tools[tool.name] = tool
        logger.debug("已注册工具: %s", tool.name)

    def register_many(self, tools: list[BaseTool]) -> None:
        """批量注册工具。"""
        for tool in tools:
            self.register(tool)

    def get(self, name: str) -> BaseTool | None:
        """按名称获取工具。"""
        return self._tools.get(name)

    def list_tools(self) -> list[BaseTool]:
        """列出所有已注册工具。"""
        return list(self._tools.values())

    def get_tool_names(self) -> list[str]:
        """列出所有工具名称。"""
        return list(self._tools.keys())

    def get_tool_specs(self) -> list[dict]:
        """获取所有工具的 OpenAI function-calling 格式列表。"""
        return [t.to_openai_tool_spec() for t in self._tools.values()]

    async def execute(self, name: str, **kwargs) -> ToolResult:
        """按名称执行工具。

        Args:
            name: 工具名称。
            **kwargs: 工具参数。

        Returns:
            ToolResult 实例。

        Raises:
            KeyError: 工具未注册。
        """
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                success=False,
                error=f"Tool '{name}' not found. Available: {self.get_tool_names()}",
            )

        try:
            return await tool.execute(**kwargs)
        except Exception as e:
            logger.error("工具 '%s' 执行失败: %s", name, e)
            return ToolResult(success=False, error=str(e))
