"""
知屿 (Zhiyu) Tool 系统

提供统一的工具接口和注册机制。
所有工具继承 BaseTool，通过 ToolRegistry 发现和调用。
接口设计兼容 MCP (Model Context Protocol) 和 OpenAI function-calling。
"""

from tools.base import BaseTool, ToolResult, ToolParameter, ToolRegistry

__all__ = ["BaseTool", "ToolResult", "ToolParameter", "ToolRegistry"]
