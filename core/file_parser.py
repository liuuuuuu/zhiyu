"""
知屿 (Zhiyu) 文件解析模块

统一解析用户上传的文件为纯文本内容。
支持格式：.txt, .md, .csv, .json, .py, .js, .html, .xml, .yaml, .yml,
          .log, .ini, .toml, .cfg, .env, .sql, .sh, .bat, .ps1, .pdf, .docx, .xlsx
"""

import csv
import io
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ── 支持的文件格式 ──────────────────────────────────

# 纯文本类（直接读取，按编码尝试）
TEXT_EXTENSIONS: frozenset[str] = frozenset({
    ".txt", ".md", ".markdown", ".csv", ".tsv",
    ".json", ".jsonl",
    ".py", ".js", ".ts", ".jsx", ".tsx", ".vue", ".html", ".htm", ".css", ".scss",
    ".xml", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".env",
    ".sql", ".sh", ".bash", ".bat", ".ps1", ".r",
    ".log", ".out", ".err",
    ".java", ".c", ".cpp", ".h", ".hpp", ".go", ".rs", ".swift", ".kt",
    ".rb", ".php", ".pl", ".lua", ".ex", ".exs",
    ".makefile", ".cmake", ".dockerfile", ".gitignore", ".editorconfig",
    ".requirements", ".pip", ".lock",
    ".proto", ".graphql",
})

# 需要特殊解析的格式
SPECIAL_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".xlsx"})

# 全部允许的格式
ALL_ALLOWED: frozenset[str] = TEXT_EXTENSIONS | SPECIAL_EXTENSIONS

# 最大文件大小（默认 10MB）
DEFAULT_MAX_SIZE_BYTES = 10 * 1024 * 1024

# 文件内容最大字符数（防止超大文件撑爆 Token 预算）
DEFAULT_MAX_CHARS = 8000


class ParsedFile:
    """解析后的文件内容。"""

    __slots__ = ("filename", "extension", "content", "char_count", "truncated")

    def __init__(
        self,
        filename: str,
        extension: str,
        content: str,
        char_count: int,
        truncated: bool = False,
    ) -> None:
        self.filename = filename
        self.extension = extension
        self.content = content
        self.char_count = char_count
        self.truncated = truncated

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "extension": self.extension,
            "content": self.content,
            "char_count": self.char_count,
            "truncated": self.truncated,
        }

    def to_context_text(self) -> str:
        """格式化为注入到 system prompt 的文本。"""
        trunc_note = "\n\n（文件内容过长，已截断）" if self.truncated else ""
        return f"📄 **{self.filename}**\n```\n{self.content}\n```{trunc_note}"


# ── 编码检测 ──────────────────────────────────

# 常见编码列表（按优先级）
_COMMON_ENCODINGS = ["utf-8", "utf-8-sig", "gbk", "gb2312", "gb18030", "big5", "shift_jis", "euc-kr", "latin-1"]


def _try_read_text(file_path: Path, max_chars: int = DEFAULT_MAX_CHARS) -> str | None:
    """尝试用多种编码读取文本文件。"""
    raw_bytes = file_path.read_bytes()

    # 限制读取大小
    if len(raw_bytes) > DEFAULT_MAX_SIZE_BYTES:
        raw_bytes = raw_bytes[:DEFAULT_MAX_SIZE_BYTES * 2]  # 多读一些以防编码转换

    for encoding in _COMMON_ENCODINGS:
        try:
            text = raw_bytes.decode(encoding)
            if len(text) > max_chars:
                text = text[:max_chars]
            return text
        except (UnicodeDecodeError, LookupError):
            continue

    # 最后用 chardet（如果可用）
    try:
        import chardet  # type: ignore
        result = chardet.detect(raw_bytes)
        if result and result["encoding"]:
            text = raw_bytes.decode(result["encoding"], errors="replace")
            if len(text) > max_chars:
                text = text[:max_chars]
            return text
    except ImportError:
        pass

    return None


def _try_read_text_from_bytes(data: bytes, max_chars: int = DEFAULT_MAX_CHARS) -> str | None:
    """从字节流尝试用多种编码解码文本。"""
    raw_bytes = data[:DEFAULT_MAX_SIZE_BYTES * 2]
    for encoding in _COMMON_ENCODINGS:
        try:
            text = raw_bytes.decode(encoding)
            if len(text) > max_chars:
                text = text[:max_chars]
            return text
        except (UnicodeDecodeError, LookupError):
            continue

    try:
        import chardet  # type: ignore
        result = chardet.detect(raw_bytes)
        if result and result["encoding"]:
            text = raw_bytes.decode(result["encoding"], errors="replace")
            if len(text) > max_chars:
                text = text[:max_chars]
            return text
    except ImportError:
        pass

    return None


# ── 特殊格式解析 ──────────────────────────────────


def _parse_csv_text(text: str) -> str:
    """将 CSV 文本转换为可读的表格格式。"""
    try:
        reader = csv.reader(io.StringIO(text))
        rows = list(reader)
        if not rows:
            return text
        # 转为 Markdown 表格
        lines = []
        for i, row in enumerate(rows):
            if i == 0:
                header = " | ".join(row)
                sep = "--- | " * (len(row) - 1) + "---"
                lines.append(f"| {header} |")
                lines.append(f"| {sep} |")
            else:
                if len(row) <= 20:  # 超长 CSV 行只保留前20列
                    line = " | ".join(row)
                    lines.append(f"| {line} |")
                else:
                    line = " | ".join(row[:20]) + f" | ...({len(row) - 20} 列省略)"
                    lines.append(f"| {line} |")
        return "\n".join(lines)
    except Exception:
        return text


def _parse_json_text(text: str) -> str:
    """将 JSON 文本格式化为可读形式。"""
    try:
        obj = json.loads(text)
        # 只保留前 50 条
        if isinstance(obj, list) and len(obj) > 50:
            obj = obj[:50]
        return json.dumps(obj, ensure_ascii=False, indent=2)
    except (json.JSONDecodeError, TypeError):
        return text


def _parse_pdf(file_path: Path) -> str | None:
    """解析 PDF 文件。"""
    # 尝试 pdfplumber（更好）
    try:
        import pdfplumber  # type: ignore
        texts = []
        with pdfplumber.open(file_path) as pdf:
            for i, page in enumerate(pdf.pages):
                if i >= 50:  # 最多50页
                    texts.append("\n\n（后续页面已省略）")
                    break
                page_text = page.extract_text()
                if page_text:
                    texts.append(page_text)
        if texts:
            return "\n\n".join(texts)
    except ImportError:
        pass
    except Exception as e:
        logger.warning("pdfplumber 解析 PDF 失败: %s", e)

    # 回退到 PyPDF2
    try:
        from PyPDF2 import PdfReader  # type: ignore
        reader = PdfReader(str(file_path))
        texts = []
        for i, page in enumerate(reader.pages):
            if i >= 50:
                texts.append("\n\n（后续页面已省略）")
                break
            page_text = page.extract_text()
            if page_text:
                texts.append(page_text)
        if texts:
            return "\n\n".join(texts)
    except ImportError:
        logger.warning("缺少 PDF 解析库，请安装: pip install pdfplumber 或 PyPDF2")
        return None
    except Exception as e:
        logger.warning("PyPDF2 解析 PDF 失败: %s", e)
        return None

    return None


def _parse_pdf_bytes(data: bytes) -> str | None:
    """从字节流解析 PDF。"""
    import tempfile
    import os

    # 写入临时文件后解析
    tmp_dir = tempfile.mkdtemp()
    try:
        tmp_path = Path(tmp_dir) / "temp.pdf"
        tmp_path.write_bytes(data)
        return _parse_pdf(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _parse_docx(file_path: Path) -> str | None:
    """解析 DOCX 文件。"""
    try:
        from docx import Document  # type: ignore
        doc = Document(str(file_path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        if not paragraphs:
            return None
        return "\n\n".join(paragraphs)
    except ImportError:
        logger.warning("缺少 DOCX 解析库，请安装: pip install python-docx")
        return None
    except Exception as e:
        logger.warning("DOCX 解析失败: %s", e)
        return None


def _parse_docx_bytes(data: bytes) -> str | None:
    """从字节流解析 DOCX。"""
    import tempfile
    import os

    tmp_dir = tempfile.mkdtemp()
    try:
        tmp_path = Path(tmp_dir) / "temp.docx"
        tmp_path.write_bytes(data)
        return _parse_docx(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _parse_xlsx(file_path: Path) -> str | None:
    """解析 XLSX 文件。"""
    try:
        from openpyxl import load_workbook  # type: ignore
        wb = load_workbook(str(file_path), read_only=True, data_only=True)
        texts = []
        for i, sheet in enumerate(wb.worksheets):
            if i >= 10:  # 最多10个sheet
                texts.append("\n\n（后续工作表已省略）")
                break
            texts.append(f"## 工作表: {sheet.title}\n")
            rows = list(sheet.iter_rows(max_row=100, values_only=True))
            if not rows:
                continue
            for j, row in enumerate(rows):
                if j >= 100:
                    texts.append("（后续行已省略）")
                    break
                line = " | ".join(str(cell) if cell is not None else "" for cell in row)
                if j == 0:
                    texts.append(f"| {line} |")
                    texts.append(f"| {'--- | ' * (len(row) - 1)}--- |")
                else:
                    texts.append(f"| {line} |")
        wb.close()
        return "\n".join(texts)
    except ImportError:
        logger.warning("缺少 XLSX 解析库，请安装: pip install openpyxl")
        return None
    except Exception as e:
        logger.warning("XLSX 解析失败: %s", e)
        return None


def _parse_xlsx_bytes(data: bytes) -> str | None:
    """从字节流解析 XLSX。"""
    import tempfile
    import os

    tmp_dir = tempfile.mkdtemp()
    try:
        tmp_path = Path(tmp_dir) / "temp.xlsx"
        tmp_path.write_bytes(data)
        return _parse_xlsx(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ── 主解析入口 ──────────────────────────────────


def parse_file(file_path: Path, max_chars: int = DEFAULT_MAX_CHARS) -> ParsedFile | None:
    """解析本地文件。

    Args:
        file_path: 文件路径。
        max_chars: 最大返回字符数。

    Returns:
        ParsedFile 对象，解析失败返回 None。
    """
    if not file_path.exists():
        logger.warning("文件不存在: %s", file_path)
        return None

    # 检查文件大小
    file_size = file_path.stat().st_size
    if file_size > DEFAULT_MAX_SIZE_BYTES:
        logger.warning("文件过大 (%d bytes): %s", file_size, file_path)
        return None

    ext = file_path.suffix.lower()

    if ext not in ALL_ALLOWED:
        logger.warning("不支持的文件格式: %s", ext)
        return None

    # 特殊格式
    if ext == ".pdf":
        content = _parse_pdf(file_path)
        if content is None:
            return None
        truncated = len(content) > max_chars
        content = content[:max_chars]
        return ParsedFile(file_path.name, ext, content, len(content), truncated)

    if ext == ".docx":
        content = _parse_docx(file_path)
        if content is None:
            return None
        truncated = len(content) > max_chars
        content = content[:max_chars]
        return ParsedFile(file_path.name, ext, content, len(content), truncated)

    if ext == ".xlsx":
        content = _parse_xlsx(file_path)
        if content is None:
            return None
        truncated = len(content) > max_chars
        content = content[:max_chars]
        return ParsedFile(file_path.name, ext, content, len(content), truncated)

    # 纯文本格式
    content = _try_read_text(file_path, max_chars=max_chars)
    if content is None:
        logger.warning("无法解码文件: %s", file_path)
        return None

    # 特殊文本后处理
    if ext == ".csv" or ext == ".tsv":
        content = _parse_csv_text(content[:max_chars * 2])  # CSV转表格可能变长
        if len(content) > max_chars:
            content = content[:max_chars]

    elif ext == ".json" or ext == ".jsonl":
        content = _parse_json_text(content[:max_chars * 2])
        if len(content) > max_chars:
            content = content[:max_chars]

    truncated = len(content) >= max_chars
    return ParsedFile(file_path.name, ext, content, len(content), truncated)


def parse_file_bytes(
    filename: str,
    data: bytes,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> ParsedFile | None:
    """从字节流解析文件（适用于 Web/API 上传场景）。

    Args:
        filename: 原始文件名（用于推断格式）。
        data: 文件字节数据。
        max_chars: 最大返回字符数。

    Returns:
        ParsedFile 对象，解析失败返回 None。
    """
    if not data:
        logger.warning("空文件数据: %s", filename)
        return None

    if len(data) > DEFAULT_MAX_SIZE_BYTES:
        logger.warning("文件过大 (%d bytes): %s", len(data), filename)
        return None

    ext = Path(filename).suffix.lower()

    if ext not in ALL_ALLOWED:
        logger.warning("不支持的文件格式: %s", ext)
        return None

    # 特殊格式
    if ext == ".pdf":
        content = _parse_pdf_bytes(data)
        if content is None:
            return None
        truncated = len(content) > max_chars
        content = content[:max_chars]
        return ParsedFile(filename, ext, content, len(content), truncated)

    if ext == ".docx":
        content = _parse_docx_bytes(data)
        if content is None:
            return None
        truncated = len(content) > max_chars
        content = content[:max_chars]
        return ParsedFile(filename, ext, content, len(content), truncated)

    if ext == ".xlsx":
        content = _parse_xlsx_bytes(data)
        if content is None:
            return None
        truncated = len(content) > max_chars
        content = content[:max_chars]
        return ParsedFile(filename, ext, content, len(content), truncated)

    # 纯文本
    content = _try_read_text_from_bytes(data, max_chars=max_chars)
    if content is None:
        logger.warning("无法解码文件: %s", filename)
        return None

    if ext == ".csv" or ext == ".tsv":
        content = _parse_csv_text(content[:max_chars * 2])
        if len(content) > max_chars:
            content = content[:max_chars]

    elif ext == ".json" or ext == ".jsonl":
        content = _parse_json_text(content[:max_chars * 2])
        if len(content) > max_chars:
            content = content[:max_chars]

    truncated = len(content) >= max_chars
    return ParsedFile(filename, ext, content, len(content), truncated)


def get_supported_extensions() -> list[str]:
    """获取所有支持的文件扩展名列表。"""
    return sorted(ALL_ALLOWED)
