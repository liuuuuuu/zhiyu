"""文件解析器快速测试。"""
from pathlib import Path
from core.file_parser import parse_file, parse_file_bytes, get_supported_extensions
import tempfile
import os


def test_extensions():
    exts = get_supported_extensions()
    assert ".txt" in exts
    assert ".pdf" in exts
    assert ".xlsx" in exts
    print(f"支持的格式: {len(exts)} 种")


def test_text_file():
    tmp = Path(tempfile.mktemp(suffix=".txt"))
    try:
        tmp.write_text("Hello 你好 World", encoding="utf-8")
        result = parse_file(tmp)
        assert result is not None
        assert result.filename.endswith(".txt")
        assert "Hello" in result.content
        assert "你好" in result.content
        assert not result.truncated
        print(f"纯文本解析 OK: {result.filename} ({result.char_count} 字符)")
    finally:
        if tmp.exists():
            os.unlink(tmp)


def test_json_file():
    tmp = Path(tempfile.mktemp(suffix=".json"))
    try:
        data = '[{"name": "test", "value": 123}]'
        tmp.write_text(data, encoding="utf-8")
        result = parse_file(tmp)
        assert result is not None
        assert '"name": "test"' in result.content
        print(f"JSON 解析 OK: {result.filename} ({result.char_count} 字符)")
    finally:
        if tmp.exists():
            os.unlink(tmp)


def test_csv_file():
    tmp = Path(tempfile.mktemp(suffix=".csv"))
    try:
        tmp.write_text("name,age\nAlice,30\nBob,25\n", encoding="utf-8")
        result = parse_file(tmp)
        assert result is not None
        assert "| name | age |" in result.content
        print(f"CSV 解析 OK: {result.filename} ({result.char_count} 字符)")
    finally:
        if tmp.exists():
            os.unlink(tmp)


def test_bytes_parse():
    result = parse_file_bytes("test.txt", b"Hello from bytes", max_chars=100)
    assert result is not None
    assert result.content == "Hello from bytes"
    print(f"字节流解析 OK: {result.filename} ({result.char_count} 字符)")


def test_unsupported_format():
    result = parse_file_bytes("test.xyz", b"data")
    assert result is None
    print("不支持格式拒绝 OK")


def test_oversized_file():
    result = parse_file_bytes("big.txt", b"x" * 20_000_000)
    assert result is None
    print("过大文件拒绝 OK")


def test_truncation():
    tmp = Path(tempfile.mktemp(suffix=".txt"))
    try:
        tmp.write_text("x" * 20000, encoding="utf-8")
        result = parse_file(tmp, max_chars=100)
        assert result is not None
        assert result.char_count == 100
        assert result.truncated
        print(f"截断 OK: {result.char_count} 字符 (truncated={result.truncated})")
    finally:
        if tmp.exists():
            os.unlink(tmp)


def test_context_text():
    tmp = Path(tempfile.mktemp(suffix=".md"))
    try:
        tmp.write_text("# Test\n\nSome content here", encoding="utf-8")
        result = parse_file(tmp)
        assert result is not None
        ctx = result.to_context_text()
        assert "Test" in ctx
        assert "Some content here" in ctx
        assert ".md" in ctx
        print(f"上下文文本 OK")
    finally:
        if tmp.exists():
            os.unlink(tmp)


def test_nonexistent_file():
    result = parse_file(Path("/nonexistent/file.txt"))
    assert result is None
    print("不存在文件拒绝 OK")


if __name__ == "__main__":
    test_extensions()
    test_text_file()
    test_json_file()
    test_csv_file()
    test_bytes_parse()
    test_unsupported_format()
    test_oversized_file()
    test_truncation()
    test_context_text()
    test_nonexistent_file()
    print("\n=== 全部文件解析测试通过 ===")
