"""
Ollama Provider

通过 Ollama 本地 API 进行对话生成和文本向量化。
Ollama 同时提供 chat 和 embedding 接口，无需额外配置。
"""

import json
import logging
from collections.abc import Generator

import requests

from providers.base import BaseLLMProvider

logger = logging.getLogger(__name__)


class OllamaProvider(BaseLLMProvider):
    """Ollama 本地 LLM Provider。

    同时支持对话生成和 Embedding，运行在本地无需 API Key。
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3",
        embedding_model: str = "",
        timeout: int = 120,
    ):
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._embedding_model = embedding_model or model
        self._timeout = timeout

        # 启动时验证连接
        try:
            resp = requests.get(f"{self._base_url}/api/tags", timeout=5)
            if resp.status_code == 200:
                models = [m["name"] for m in resp.json().get("models", [])]
                logger.info("Ollama 可用模型: %s", models)
                if model not in models:
                    logger.warning(
                        "模型 '%s' 未找到，可能需要先 ollama pull %s", model, model,
                    )
        except requests.RequestException:
            logger.warning("无法连接 Ollama 服务 (%s)，请确保 ollama serve 已启动", base_url)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        **kwargs,
    ) -> str:
        if temperature is None:
            temperature = 0.7

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        return self.generate_messages(messages, temperature)

    def generate_messages(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        **kwargs,
    ) -> str:
        if temperature is None:
            temperature = 0.7

        try:
            resp = requests.post(
                f"{self._base_url}/api/chat",
                json={
                    "model": self._model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": temperature},
                },
                timeout=self._timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            content = data.get("message", {}).get("content", "")
            return content.strip() if content else ""
        except requests.RequestException as e:
            logger.error("Ollama 生成失败: %s", e)
            return f"（Ollama 调用失败: {e}）"

    def generate_messages_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        **kwargs,
    ) -> Generator[str, None, None]:
        if temperature is None:
            temperature = 0.7

        try:
            resp = requests.post(
                f"{self._base_url}/api/chat",
                json={
                    "model": self._model,
                    "messages": messages,
                    "stream": True,
                    "options": {"temperature": temperature},
                },
                timeout=self._timeout,
                stream=True,
            )
            resp.raise_for_status()

            has_content = False
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    delta = data.get("message", {}).get("content", "")
                    if delta:
                        has_content = True
                        yield delta
                except json.JSONDecodeError:
                    continue

            if not has_content:
                yield "嗯...让我想想。"

        except requests.RequestException as e:
            logger.error("Ollama 流式生成失败: %s", e)
            yield f"（Ollama 网络错误: {e}）"

    def get_embedding(self, text: str) -> list[float]:
        try:
            resp = requests.post(
                f"{self._base_url}/api/embeddings",
                json={
                    "model": self._embedding_model,
                    "prompt": text,
                },
                timeout=self._timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            embedding = data.get("embedding", [])
            if not embedding:
                logger.warning("Ollama Embedding 返回空向量")
            return embedding
        except requests.RequestException as e:
            logger.error("Ollama Embedding 失败: %s", e)
            raise

    @property
    def model(self) -> str:
        return self._model
