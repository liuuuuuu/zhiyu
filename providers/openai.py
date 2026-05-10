"""
OpenAI Provider

通过 OpenAI SDK 调用 OpenAI 官方 API。
"""

import logging
from collections.abc import Generator

from openai import OpenAI, APITimeoutError, APIConnectionError, RateLimitError

from providers.base import BaseLLMProvider
from providers.base import BaseEmbeddingProvider
from providers.retry import retry_with_backoff

logger = logging.getLogger(__name__)


class OpenAIProvider(BaseLLMProvider):
    """OpenAI LLM Provider。

    对话和 Embedding 均可通过 OpenAI 官方 API 完成。
    """

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        model: str = "gpt-4o",
        embedding_model: str = "text-embedding-3-small",
        timeout: int = 30,
        max_retries: int = 3,
    ):
        self._api_key = api_key
        self._model = model
        self._embedding_model = embedding_model
        self._timeout = timeout
        self._max_retries = max_retries

        kwargs = {"api_key": api_key, "timeout": timeout}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)

        logger.info("OpenAI 客户端: %s / %s", base_url or "api.openai.com", model)

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
    ) -> str:
        if temperature is None:
            temperature = 0.7

        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )

        content = response.choices[0].message.content
        return content.strip() if content else ""

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def generate_messages(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
    ) -> str:
        if temperature is None:
            temperature = 0.7

        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
        )

        content = response.choices[0].message.content
        return content.strip() if content else ""

    def generate_messages_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
    ) -> Generator[str, None, None]:
        if temperature is None:
            temperature = 0.7

        try:
            stream = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=temperature,
                stream=True,
            )

            has_content = False
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    has_content = True
                    yield chunk.choices[0].delta.content

            if not has_content:
                yield "嗯...让我想想。"

        except (APITimeoutError, APIConnectionError) as e:
            logger.error("流式生成网络错误: %s", e)
            yield "网络不太稳定，能再说一次吗？"
        except RateLimitError as e:
            logger.error("流式生成触发限流: %s", e)
            yield "现在有点忙，稍等一下再聊好吗？"
        except Exception as e:
            logger.error("流式生成失败: %s", e)
            yield "不好意思，我现在有点走神了，能再说一次吗？"

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def get_embedding(self, text: str) -> list[float]:
        response = self._client.embeddings.create(
            model=self._embedding_model,
            input=text,
        )
        return response.data[0].embedding

    @property
    def model(self) -> str:
        return self._model


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """独立的 OpenAI Embedding Provider。"""

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        model: str = "text-embedding-3-small",
        timeout: int = 30,
    ):
        self._model = model
        kwargs = {"api_key": api_key, "timeout": timeout}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def get_embedding(self, text: str) -> list[float]:
        response = self._client.embeddings.create(
            model=self._model,
            input=text,
        )
        return response.data[0].embedding

    @property
    def dimension(self) -> int:
        dimension_map = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }
        return dimension_map.get(self._model, 1536)
