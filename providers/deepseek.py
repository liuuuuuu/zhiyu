"""
DeepSeek Provider

通过 OpenAI SDK 调用 DeepSeek API 进行对话生成，
使用独立的 Embedding 服务（如 SiliconFlow）进行文本向量化。
"""

import logging
from collections.abc import Generator

from openai import OpenAI, APITimeoutError, APIConnectionError, RateLimitError

from providers.base import BaseLLMProvider
from providers.retry import retry_with_backoff

logger = logging.getLogger(__name__)


class DeepSeekProvider(BaseLLMProvider):
    """DeepSeek LLM Provider。

    对话使用 DeepSeek API，Embedding 使用独立服务
    （DeepSeek 不提供 Embedding 接口）。
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        embedding_api_key: str = "",
        embedding_base_url: str = "",
        embedding_model: str = "text-embedding-v3",
        timeout: int = 30,
        max_retries: int = 3,
    ):
        self._api_key = api_key
        self._base_url = base_url
        self._model = model
        self._timeout = timeout
        self._max_retries = max_retries

        # 对话客户端
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
        )

        # Embedding 客户端
        emb_key = embedding_api_key or api_key
        if not embedding_base_url.strip():
            raise ValueError(
                "未配置 EMBEDDING_BASE_URL。Embedding 服务必须使用独立的 base_url，"
                "不能回退到对话模型地址。"
            )
        if embedding_base_url == base_url and "deepseek" in base_url:
            raise ValueError(
                "EMBEDDING_BASE_URL 不能指向 DeepSeek 对话接口。"
                "请配置独立的 Embedding 服务地址，例如 SiliconFlow。"
            )
        self._emb_client = OpenAI(
            api_key=emb_key,
            base_url=embedding_base_url,
            timeout=timeout,
        )
        self._embedding_model = embedding_model

        logger.info("DeepSeek 对话客户端: %s / %s", base_url, model)
        logger.info("DeepSeek Embedding: %s / %s", embedding_base_url, embedding_model)

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        **kwargs,
    ) -> str:
        """调用 LLM 生成回复（兼容旧接口）。"""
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
        if content is None:
            logger.warning("LLM 返回空内容")
            return ""
        return content.strip()

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def generate_messages(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        **kwargs,
    ) -> str:
        """使用 messages 数组生成回复。"""
        if temperature is None:
            temperature = 0.7

        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
        )

        content = response.choices[0].message.content
        if content is None:
            logger.warning("LLM 返回空内容")
            return ""
        return content.strip()

    def generate_messages_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        **kwargs,
    ) -> Generator[str, None, None]:
        """流式生成回复。"""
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
                logger.warning("流式生成未返回任何内容")
                yield "嗯...让我想想。"

        except (APITimeoutError, APIConnectionError) as e:
            logger.error("流式生成网络错误: %s", e)
            yield "网络不太稳定，能再说一次吗？"
        except RateLimitError as e:
            logger.error("流式生成触发限流: %s", e)
            yield "现在有点忙，稍等一下再聊好吗？"
        except Exception as e:
            logger.error("流式生成失败，返回降级消息: %s", e)
            yield "不好意思，我现在有点走神了，能再说一次吗？"

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def get_embedding(self, text: str) -> list[float]:
        """获取文本的向量表示。"""
        response = self._emb_client.embeddings.create(
            model=self._embedding_model,
            input=text,
        )
        return response.data[0].embedding

    @property
    def model(self) -> str:
        return self._model
