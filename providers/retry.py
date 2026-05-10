"""
通用的指数退避重试机制。

从 core/llm_client.py 提取，使其可被任意 Provider 使用。
"""

import logging
import time
from functools import wraps

from openai import APITimeoutError, APIConnectionError, RateLimitError, APIStatusError

logger = logging.getLogger(__name__)


def retry_with_backoff(max_retries: int = 3, base_delay: float = 1.0):
    """指数退避重试装饰器。

    仅对可重试的异常（超时、连接错误、速率限制）进行重试，
    对客户端错误（4xx，非 429）直接抛出。

    Args:
        max_retries: 最大重试次数（不含首次调用）。
        base_delay: 基础延迟秒数，每次重试乘以 2^retry_count。
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except (APITimeoutError, APIConnectionError, RateLimitError) as e:
                    last_exception = e
                    if attempt < max_retries:
                        delay = base_delay * (2 ** attempt)
                        logger.warning(
                            "LLM 调用失败 (第 %d 次)，%ss 后重试: %s",
                            attempt + 1, delay, str(e),
                        )
                        time.sleep(delay)
                    else:
                        logger.error(
                            "LLM 调用已达最大重试次数 (%d)，放弃: %s",
                            max_retries, str(e),
                        )
                except APIStatusError as e:
                    if 400 <= e.status_code < 500 and e.status_code != 429:
                        logger.error("LLM 客户端错误 (HTTP %d): %s", e.status_code, str(e))
                        raise
                    last_exception = e
                    if attempt < max_retries:
                        delay = base_delay * (2 ** attempt)
                        logger.warning(
                            "LLM 服务端错误 (HTTP %d, 第 %d 次)，%ss 后重试: %s",
                            e.status_code, attempt + 1, delay, str(e),
                        )
                        time.sleep(delay)
                    else:
                        logger.error(
                            "LLM 服务端错误已达最大重试次数 (HTTP %d): %s",
                            e.status_code, str(e),
                        )
            raise last_exception  # type: ignore

        return wrapper

    return decorator
