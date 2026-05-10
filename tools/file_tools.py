"""
文件操作工具

提供文件解析、搜索、防幻觉问答等能力。
内部调用现有的 file_parser 和 file_grounding 模块。
"""

import logging
from pathlib import Path

from tools.base import BaseTool, ToolResult, ToolParameter

logger = logging.getLogger(__name__)


class FileParseTool(BaseTool):
    """解析文件为纯文本内容。

    支持格式: txt, md, csv, json, py, js, html, xml, yaml, pdf, docx, xlsx 等。
    """

    name = "file_parse"
    description = (
        "Parse a file into plain text content. "
        "Supports txt, md, csv, json, py, js, html, xml, yaml, pdf, docx, xlsx, and more."
    )

    def __init__(self, max_chars: int = 8000):
        self._max_chars = max_chars

    @property
    def parameters_schema(self) -> list[ToolParameter]:
        return [
            ToolParameter("file_path", "string", "Absolute path to the file"),
            ToolParameter(
                "max_chars", "integer",
                "Maximum characters to return",
                required=False, default=self._max_chars,
            ),
        ]

    async def execute(self, file_path: str, max_chars: int | None = None) -> ToolResult:
        from core.file_parser import parse_file

        if max_chars is None:
            max_chars = self._max_chars

        try:
            parsed = parse_file(Path(file_path), max_chars=max_chars)
            if parsed is None:
                return ToolResult(
                    success=False,
                    error=f"Failed to parse '{file_path}': unsupported format or empty file",
                )
            return ToolResult(
                success=True,
                content=parsed.content,
                metadata={
                    "filename": parsed.filename,
                    "char_count": parsed.char_count,
                    "truncated": parsed.truncated,
                },
            )
        except FileNotFoundError:
            return ToolResult(success=False, error=f"File not found: {file_path}")
        except Exception as e:
            return ToolResult(success=False, error=str(e))


class FileSearchTool(BaseTool):
    """在文件内容中搜索特定信息。

    对文件内容进行分块检索，返回最相关的片段。
    """

    name = "file_search"
    description = (
        "Search for specific information within file contents. "
        "Returns the most relevant text chunks."
    )

    def __init__(self, top_k: int = 6):
        self._top_k = top_k

    @property
    def parameters_schema(self) -> list[ToolParameter]:
        return [
            ToolParameter("query", "string", "Search query or question"),
            ToolParameter("file_path", "string", "Path to the file to search"),
            ToolParameter(
                "top_k", "integer",
                "Number of top results to return",
                required=False, default=self._top_k,
            ),
        ]

    async def execute(
        self,
        query: str,
        file_path: str,
        top_k: int | None = None,
    ) -> ToolResult:
        from core.file_parser import parse_file
        from core.file_grounding import FileGroundingService

        if top_k is None:
            top_k = self._top_k

        try:
            parsed = parse_file(Path(file_path))
            if parsed is None:
                return ToolResult(
                    success=False,
                    error=f"Failed to parse file: {file_path}",
                )

            file_contents = [parsed.to_dict()]
            chunks = FileGroundingService.select_relevant_file_chunks(
                query, file_contents, top_k=top_k,
            )

            if not chunks:
                return ToolResult(
                    success=True,
                    content="No relevant content found in the file.",
                    metadata={"query": query, "file": file_path},
                )

            combined = "\n---\n".join(
                f"[行 {c.get('start_line', '?')}-{c.get('end_line', '?')}] {c.get('content', '')}"
                for c in chunks
            )
            return ToolResult(
                success=True,
                content=combined,
                metadata={
                    "query": query,
                    "file": file_path,
                    "chunks_found": len(chunks),
                },
            )
        except FileNotFoundError:
            return ToolResult(success=False, error=f"File not found: {file_path}")
        except Exception as e:
            return ToolResult(success=False, error=str(e))


class FileGroundingTool(BaseTool):
    """基于文件内容生成防幻觉的引用回答。

    仅在文件中找到明确证据时才回答，否则明确告知未找到。
    """

    name = "file_grounding"
    description = (
        "Answer questions based strictly on file contents with evidence citations. "
        "Only answers from what is explicitly in the file — no hallucination."
    )

    def __init__(self, llm_client=None, settings=None):
        self._llm_client = llm_client
        self._settings = settings

    @property
    def parameters_schema(self) -> list[ToolParameter]:
        return [
            ToolParameter("user_input", "string", "User's question about the files"),
            ToolParameter(
                "file_paths", "string",
                "JSON array of file paths, e.g. '[\"/path/to/a.pdf\", \"/path/to/b.docx\"]'",
            ),
        ]

    async def execute(self, user_input: str, file_paths: str = "[]") -> ToolResult:
        import json as _json

        try:
            paths = _json.loads(file_paths)
            if not isinstance(paths, list):
                return ToolResult(success=False, error="file_paths must be a JSON array")
        except _json.JSONDecodeError:
            return ToolResult(success=False, error="file_paths must be a valid JSON array")

        from core.file_parser import parse_file

        file_contents = []
        for fp in paths:
            parsed = parse_file(Path(fp))
            if parsed:
                file_contents.append(parsed.to_dict())

        if not file_contents:
            return ToolResult(success=False, error="No files could be parsed")

        from core.file_grounding import FileGroundingService

        service = FileGroundingService(self._llm_client, self._settings)
        reply = service.generate_file_grounded_reply(user_input, file_contents)

        return ToolResult(
            success=True,
            content=reply,
            metadata={
                "files": [f["filename"] for f in file_contents],
                "file_count": len(file_contents),
            },
        )
