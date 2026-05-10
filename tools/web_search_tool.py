"""
Web 搜索工具 (Stub)

预留接口，供未来实现真实的 Web 搜索能力。
"""

from tools.base import BaseTool, ToolResult, ToolParameter


class WebSearchTool(BaseTool):
    """通过搜索引擎获取网页信息（stub 实现）。"""

    name = "web_search"
    description = "Search the web for current information and return summarized results."

    @property
    def parameters_schema(self) -> list[ToolParameter]:
        return [
            ToolParameter("query", "string", "Search query string"),
            ToolParameter(
                "max_results", "integer",
                "Maximum number of results",
                required=False, default=5,
            ),
        ]

    async def execute(self, query: str, max_results: int = 5) -> ToolResult:
        return ToolResult(
            success=False,
            error="WebSearchTool is not yet implemented. Coming in a future release.",
        )
