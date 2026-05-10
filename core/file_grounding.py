"""
知屿 (Zhiyu) 文件证据化回答模块

将文件问答的防幻觉逻辑集中管理：
- 文件追问路由判断
- 关键词提取与分块检索
- 结构化证据 JSON 解析
- 代码级证据验真
- 概览模式与兜底预览
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


class FileGroundingService:
    """文件问答防幻觉服务。"""

    def __init__(self, llm_client: Any, settings: Any) -> None:
        self._llm = llm_client
        self._settings = settings

    @staticmethod
    def clean_json_payload(text: str) -> str:
        """清理模型返回的 JSON 文本（兼容 Markdown 代码块）。"""
        text = text.strip()
        match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?\s*```$", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return text

    @staticmethod
    def is_overview_request(query: str) -> bool:
        """判断用户是否在请求先看/概览文件内容。"""
        q = query.lower()
        markers = (
            "看看", "看下", "看一看", "读一下", "先读", "先看看", "概览", "概述", "总结", "摘要",
            "review", "overview", "summar", "take a look",
        )
        return any(m in q for m in markers)

    @staticmethod
    def should_route_to_active_file(
        query: str,
        active_file_contents: list[dict[str, Any]],
    ) -> bool:
        """判断用户本轮是否在追问最近上传的文件。"""
        q = query.lower().strip()
        if not q:
            return False

        followup_markers = (
            "你看到了什么", "你看到什么", "你看到了啥", "看到了什么",
            "这个故事", "这篇故事", "这份文档", "这份文件", "这个文件",
            "讲了什么", "说了什么", "总结一下", "概括一下", "继续看",
            "what did you see", "summarize this", "this file", "this story",
        )
        if any(m in q for m in followup_markers):
            return True

        for f in active_file_contents:
            name = str(f.get("filename", "")).strip().lower()
            if name and name in q:
                return True

        return False

    @staticmethod
    def extract_query_keywords(query: str) -> list[str]:
        """从问题中提取关键词（中英文混合）。"""
        query = re.sub(r"\[分享文件:[^\]]+\]", "", query)

        chinese_words = re.findall(r"[\u4e00-\u9fff]{2,}", query)
        latin_words = re.findall(r"[A-Za-z0-9_]{2,}", query.lower())
        words = chinese_words + latin_words
        stopwords = {
            "这个", "那个", "什么", "怎么", "为什么", "多少", "是否", "可以", "关于",
            "分享", "文件", "文档", "看看", "看下", "看一看", "读一下", "来看看", "你来看看",
            "the", "and", "for", "with", "what", "when", "where", "which", "who", "how",
        }

        result: list[str] = []
        seen: set[str] = set()
        for w in words:
            if w in stopwords:
                continue
            key = w.lower()
            if key in seen:
                continue
            seen.add(key)
            result.append(w)
            if len(result) >= 12:
                break
        return result

    @staticmethod
    def chunk_file_content(
        filename: str,
        content: str,
        chunk_lines: int = 40,
        overlap_lines: int = 10,
    ) -> list[dict[str, Any]]:
        """将文件按行切块并保留原始行号范围。"""
        rows = content.splitlines()
        if not rows:
            return []

        chunks: list[dict[str, Any]] = []
        step = max(1, chunk_lines - overlap_lines)
        for start in range(0, len(rows), step):
            end = min(len(rows), start + chunk_lines)
            text = "\n".join(rows[start:end]).strip()
            if not text:
                continue
            chunks.append({
                "filename": filename,
                "line_start": start + 1,
                "line_end": end,
                "text": text,
            })
            if end >= len(rows):
                break
        return chunks

    def select_relevant_file_chunks(
        self,
        query: str,
        file_contents: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """基于关键词重叠选择与问题最相关的文件片段。"""
        if top_k is None:
            top_k = int(getattr(self._settings, "file_grounding_top_k", 6))

        keywords = self.extract_query_keywords(query)
        all_chunks: list[dict[str, Any]] = []
        for f in file_contents:
            filename = str(f.get("filename", "")).strip()
            content = str(f.get("content", ""))
            if not filename or not content:
                continue
            all_chunks.extend(self.chunk_file_content(filename, content))

        if not all_chunks:
            return []

        if not keywords:
            return all_chunks[: min(top_k, len(all_chunks))]

        scored: list[tuple[int, dict[str, Any]]] = []
        for chunk in all_chunks:
            text_lower = chunk["text"].lower()
            score = 0
            for kw in keywords:
                if kw.lower() in text_lower:
                    score += 1
            scored.append((score, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        best = [c for s, c in scored if s > 0][:top_k]
        if best:
            return best

        return all_chunks[: min(3, len(all_chunks))]

    @staticmethod
    def validate_file_evidence(
        evidence: list[dict[str, Any]],
        file_contents: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """验证证据是否真实存在于上传文件中。"""
        if not evidence:
            return []

        file_map: dict[str, list[str]] = {}
        for f in file_contents:
            name = str(f.get("filename", "")).strip()
            content = str(f.get("content", ""))
            if name:
                file_map[name] = content.splitlines()

        valid: list[dict[str, Any]] = []
        for ev in evidence:
            try:
                filename = str(ev.get("filename", "")).strip()
                line_start = int(ev.get("line_start", 0))
                line_end = int(ev.get("line_end", 0))
                quote = str(ev.get("quote", "")).strip()
            except Exception:
                continue

            if not filename or filename not in file_map or not quote:
                continue
            if line_start <= 0 or line_end < line_start:
                continue

            rows = file_map[filename]
            if line_end > len(rows):
                continue

            snippet = "\n".join(rows[line_start - 1: line_end]).strip()
            file_text = "\n".join(rows)
            if quote in snippet and quote in file_text:
                valid.append({
                    "filename": filename,
                    "line_start": line_start,
                    "line_end": line_end,
                    "quote": quote,
                })

        return valid

    @staticmethod
    def fallback_preview_from_chunks(
        candidate_chunks: list[dict[str, Any]],
        file_contents: list[dict[str, Any]],
    ) -> str:
        """概览场景兜底：返回可验证的片段预览，避免空拒答。"""
        if not candidate_chunks:
            return "文件中未提及该信息。"

        lines = ["我先基于当前可见片段给你一个简要预览："]
        for chunk in candidate_chunks[:2]:
            snippet_lines = [ln.strip() for ln in chunk["text"].splitlines() if ln.strip()]
            snippet = " ".join(snippet_lines[:2])
            if len(snippet) > 80:
                snippet = snippet[:80] + "..."
            lines.append(
                f"- [{chunk['filename']}:L{chunk['line_start']}-L{chunk['line_end']}] {snippet}"
            )

        if any(bool(f.get("truncated", False)) for f in file_contents):
            lines.append("注意：文件已截断，预览仅覆盖当前可见部分。")

        return "\n".join(lines)

    def generate_file_grounded_reply(
        self,
        user_input: str,
        file_contents: list[dict[str, Any]],
    ) -> str:
        """文件问答主流程：检索 -> 结构化提取 -> 代码验真 -> 输出。"""
        overview_mode = self.is_overview_request(user_input)

        candidate_chunks = self.select_relevant_file_chunks(user_input, file_contents)
        if not candidate_chunks:
            return "文件中未提及该信息。"

        chunk_lines = []
        for c in candidate_chunks:
            chunk_lines.append(
                f"[{c['filename']}:L{c['line_start']}-L{c['line_end']}]\n{c['text']}"
            )
        chunk_context = "\n\n".join(chunk_lines)

        verifier_prompt = (
            "你是文件证据问答引擎。只能基于已给文件内容作答。"
            "输出必须是 JSON，且不要输出任何额外文本。"
            "JSON 格式如下："
            "{\"answer\":\"简洁回答\",\"unsupported\":false,"
            "\"evidence\":[{\"filename\":\"文件名\",\"line_start\":1,\"line_end\":1,\"quote\":\"原文精确片段\"}]}。"
            "规则："
            "1) quote 必须是文件原文中的连续片段；"
            "2) 若无法从文件得到答案，返回 unsupported=true，answer=\"文件中未提及该信息\"，evidence=[]；"
            "3) unsupported=false 时必须提供证据；"
            "4) 你只能使用“候选片段”中的内容，不得引用候选片段外的信息。"
        )
        if overview_mode:
            verifier_prompt += (
                "5) 用户是在让你先浏览文件，请给出不超过3条的简要概览，"
                "每条都必须可被 evidence 支撑，不要扩写剧情。"
            )

        messages = [
            {"role": "system", "content": verifier_prompt},
            {
                "role": "user",
                "content": (
                    f"问题：{user_input}\n\n"
                    f"候选片段（仅可依据这些片段）：\n{chunk_context}"
                ),
            },
        ]

        raw = self._llm.generate_messages(messages=messages, temperature=0.0)
        cleaned = self.clean_json_payload(raw)
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning("文件证据 JSON 解析失败，触发保守回复")
            return "文件中未提及该信息。"

        unsupported = bool(payload.get("unsupported", False))
        answer = str(payload.get("answer", "")).strip()
        evidence = payload.get("evidence", [])
        if not isinstance(evidence, list):
            evidence = []

        valid_evidence = self.validate_file_evidence(evidence, file_contents)
        min_default = int(getattr(self._settings, "file_grounding_min_evidence", 2))
        min_evidence = 1 if overview_mode else (min_default if len(user_input) >= 8 else 1)

        if unsupported or not answer or len(valid_evidence) < min_evidence:
            if overview_mode:
                return self.fallback_preview_from_chunks(candidate_chunks, file_contents)
            return "文件中未提及该信息。"

        quote_max = int(getattr(self._settings, "file_grounding_quote_max_chars", 120))
        lines = [f"结论：{answer}", "证据："]
        for ev in valid_evidence[:3]:
            quote = ev["quote"]
            if len(quote) > quote_max:
                quote = quote[:quote_max] + "..."
            lines.append(
                f"- [{ev['filename']}:L{ev['line_start']}-L{ev['line_end']}] {quote}"
            )

        if any(bool(f.get("truncated", False)) for f in file_contents):
            lines.append("注意：当前文件存在截断，结论可能不完整。")

        return "\n".join(lines)
