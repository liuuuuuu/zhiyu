"""
知屿 (Zhiyu) 对话主题追踪模块

滑动窗口检测当前对话的话题类型，为记忆检索和性格场景切换提供话题信号。
每 3 轮调用一次 LLM 做轻量主题分类，使用极简 prompt（~200 token）。
"""

import json
import logging
from dataclasses import dataclass, field

from core.prompts import load_prompt

logger = logging.getLogger(__name__)

# 话题枚举
VALID_TOPICS = {
    "daily",       # 日常闲聊
    "emotional",   # 情感倾诉
    "work_study",  # 工作学习
    "hobby",       # 兴趣爱好
    "health",      # 健康生活
    "life_plan",   # 人生规划
    "other",       # 其他
}

# 话题中文映射
TOPIC_LABELS = {
    "daily": "日常闲聊",
    "emotional": "情感倾诉",
    "work_study": "工作学习",
    "hobby": "兴趣爱好",
    "health": "健康生活",
    "life_plan": "人生规划",
    "other": "其他",
}

# 话题 → 场景映射（用于性格场景切换）
TOPIC_SCENE_MAP = {
    "emotional": "confiding",
    "work_study": "discussion",
    "hobby": "sharing",
    "daily": "casual",
    "health": "casual",
    "life_plan": "discussion",
    "other": "casual",
}


@dataclass
class TopicResult:
    """话题检测结果。"""

    topic: str = "other"
    confidence: float = 0.0
    reasoning: str = ""
    changed: bool = False  # 相比上次是否发生变化


class TopicTracker:
    """对话主题追踪器。

    滑动窗口（最近 6 轮对话），每 3 轮调用 LLM 做一次主题分类。
    LLM 调用失败时静默降级，不影响主对话流程。

    Args:
        llm_client: LLM 客户端实例。
    """

    def __init__(self, llm_client) -> None:
        self._llm = llm_client
        self._detect_prompt = load_prompt("detect_topic.txt")

        # 滑动窗口
        self._window: list[str] = []  # 存储用户输入
        self._max_window = 6
        self._detect_interval = 3  # 每 N 轮检测一次

        # 状态
        self._round_count = 0
        self._current_topic: str = "other"
        self._last_result: TopicResult = TopicResult()

    def record(self, user_input: str) -> None:
        """记录一轮用户输入到滑动窗口。

        Args:
            user_input: 用户当前输入文本。
        """
        self._round_count += 1
        self._window.append(user_input)

        # 保持窗口大小
        if len(self._window) > self._max_window:
            self._window = self._window[-self._max_window:]

    def detect(self) -> TopicResult:
        """检测当前对话主题。

        仅在满足检测间隔时调用 LLM，否则返回上次结果。
        LLM 调用失败时返回上次结果（降级）。

        Returns:
            话题检测结果。
        """
        # 未达到检测间隔，返回缓存
        if self._round_count % self._detect_interval != 0:
            return self._last_result

        # 窗口为空
        if not self._window:
            return self._last_result

        if not self._detect_prompt:
            return self._last_result

        # 构建 prompt
        window_text = "\n".join(
            f"第{i+1}轮: {msg}" for i, msg in enumerate(self._window)
        )

        try:
            raw = self._llm.generate(
                system_prompt=self._detect_prompt,
                user_prompt=f"以下是近期的对话记录：\n\n{window_text}",
                temperature=0.1,
            )

            # 清理 JSON
            cleaned = raw.strip()
            # 移除可能的 Markdown 代码块
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()

            data = json.loads(cleaned)
            topic = str(data.get("topic", "other")).strip().lower()
            confidence = float(data.get("confidence", 0.5))
            reasoning = str(data.get("reasoning", ""))

            # 校验话题合法性
            if topic not in VALID_TOPICS:
                topic = "other"

            # 确保置信度在合理范围
            confidence = max(0.0, min(1.0, confidence))

            changed = topic != self._current_topic
            if changed:
                logger.info(
                    "话题切换: %s → %s (置信度 %.2f)",
                    TOPIC_LABELS.get(self._current_topic, self._current_topic),
                    TOPIC_LABELS.get(topic, topic),
                    confidence,
                )
                self._current_topic = topic

            self._last_result = TopicResult(
                topic=topic,
                confidence=confidence,
                reasoning=reasoning,
                changed=changed,
            )

        except Exception as e:
            logger.debug("话题检测失败，使用上次结果: %s", e)

        return self._last_result

    @property
    def current_topic(self) -> str:
        """获取当前话题标识。"""
        return self._current_topic

    @property
    def topic_label(self) -> str:
        """获取当前话题的中文标签。"""
        return TOPIC_LABELS.get(self._current_topic, "其他")

    def suggested_scene(self) -> str:
        """根据当前话题建议人格场景。

        Returns:
            场景名称（"casual"/"confiding"/"sharing"/"discussion"）。
        """
        return TOPIC_SCENE_MAP.get(self._current_topic, "casual")

    def reset(self) -> None:
        """重置追踪器状态。"""
        self._window.clear()
        self._round_count = 0
        self._current_topic = "other"
        self._last_result = TopicResult()
