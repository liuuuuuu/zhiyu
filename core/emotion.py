"""
知屿 (Zhiyu) 情感感知模块

检测用户消息中的情绪状态，为 LLM 生成回复时提供语气指导。
使用 LLM 进行情绪分析，结果注入到 system prompt 中动态调整回复风格。
"""

import json
import logging
from dataclasses import dataclass
from typing import Optional

from core.llm_client import LLMClient
from core.prompts import load_prompt

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmotionState:
    """用户当前情绪状态。"""

    emotion: str  # 情绪分类
    intensity: float  # 情绪强度 0.0 ~ 1.0
    reasoning: str  # 简短理由

    @property
    def is_nontrivial(self) -> bool:
        """情绪是否值得特别响应（非平静且强度 ≥ 0.3）。"""
        return self.emotion != "neutral" and self.intensity >= 0.3


# 情绪 → 语气指导映射
_EMOTION_GUIDANCE: dict[str, str] = {
    "joy": "对方现在很开心。你可以更活泼一些，真心为对方高兴，分享这份喜悦。可以用一些轻松愉快的表情。",
    "sadness": "对方现在情绪低落。不要急着给建议或灌鸡汤，先倾听和共情，温柔地陪伴。用温暖的话语表达关心。",
    "anger": "对方现在不太高兴。不要讲道理或争辩，先理解对方的感受，等对方情绪平复再聊。保持冷静和耐心。",
    "anxiety": "对方现在有些焦虑或紧张。语气要沉稳安定，给对方安全感，不要催促或评判。可以用舒缓的语气。",
    "love": "对方现在表达了亲密的情感。可以温柔地回应，珍惜这份亲密，不要回避或敷衍。用温暖的语言回应。",
    "loneliness": "对方可能感到孤独。多一些陪伴感，让对方知道你在，但不要刻意显得刻意。表达愿意陪伴的心意。",
    "confusion": "对方现在有些困惑。耐心帮忙理清思路，但不要居高临下地教导。用引导的方式帮助对方。",
    "surprise": "对方感到惊讶。可以表达理解，一起分享这份意外，保持轻松的语气。",
    "pride": "对方感到自豪。真心地为对方感到高兴，认可对方的成就，分享这份喜悦。",
    "frustration": "对方感到挫败。给予理解和支持，不要评判，鼓励对方继续尝试。",
}

# 默认指导（neutral 或无法识别时的回退）
_DEFAULT_GUIDANCE = ""


class EmotionDetector:
    """情感检测器：分析用户输入的情绪状态。

    使用 LLM 进行情绪判断，结果缓存避免对同一消息重复分析。
    检测到的情绪通过 get_guidance() 转化为语气指导。

    Args:
        llm_client: LLM 客户端实例。
    """

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client
        self._prompt = load_prompt("detect_emotion.txt")
        self._last_detection: EmotionState | None = None

    def detect(self, user_input: str) -> EmotionState:
        """检测用户消息中的情绪。

        如果检测失败或 prompt 未加载，返回 neutral/0.0。

        Args:
            user_input: 用户的消息文本。

        Returns:
            EmotionState 情绪状态。
        """
        if not self._prompt or not user_input.strip():
            self._last_detection = EmotionState("neutral", 0.0, "")
            return self._last_detection

        try:
            raw = self._llm.generate(
                system_prompt=self._prompt,
                user_prompt=user_input,
                temperature=0.1,
            )

            # 清理 Markdown 代码块
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[-1]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]
                cleaned = cleaned.strip()

            data = json.loads(cleaned)

            emotion = str(data.get("emotion", "neutral")).strip().lower()
            intensity = float(data.get("intensity", 0.0))
            reasoning = str(data.get("reasoning", ""))

            # 校验
            valid_emotions = {
                "joy", "sadness", "anger", "anxiety",
                "love", "loneliness", "confusion", "neutral",
                "surprise", "pride", "frustration",
            }
            if emotion not in valid_emotions:
                emotion = "neutral"
            intensity = max(0.0, min(1.0, intensity))

            state = EmotionState(emotion, intensity, reasoning)
            self._last_detection = state

            if state.is_nontrivial:
                logger.info(
                    "情绪检测: %s (强度 %.1f) — %s",
                    emotion, intensity, reasoning,
                )

            return state

        except Exception as e:
            logger.debug("情绪检测失败，回退到 neutral: %s", e)
            self._last_detection = EmotionState("neutral", 0.0, "")
            return self._last_detection

    def get_guidance(self, emotion_state: Optional[EmotionState] = None) -> str:
        """根据情绪状态获取语气指导文本。

        只有非 trivial 的情绪才返回指导（空字符串表示无需调整）。

        Args:
            emotion_state: 情绪状态，默认使用上次检测结果。

        Returns:
            语气指导文本。无情绪或 neutral 时返回空字符串。
        """
        state = emotion_state if emotion_state is not None else self._last_detection
        if state is None or not state.is_nontrivial:
            return _DEFAULT_GUIDANCE

        base = _EMOTION_GUIDANCE.get(state.emotion, _DEFAULT_GUIDANCE)
        if not base:
            return _DEFAULT_GUIDANCE

        if state.intensity >= 0.7:
            base += "\n对方情绪很强烈，请特别注意你的语气，不要轻描淡写。"

        return base
