"""
知屿 (Zhiyu) 对话深度增强模块

提供话题展开、追问、故事讲述等能力，使对话更具人类特征。
通过分析对话上下文，生成自然的追问和话题延伸。
"""

import logging
import random
from typing import Optional

from core.llm_client import LLMClient
from core.prompts import load_prompt

logger = logging.getLogger(__name__)


class ConversationDepthEnhancer:
    """对话深度增强器。

    根据对话历史和当前主题，生成自然的追问和话题延伸。

    Args:
        llm_client: LLM 客户端实例。
    """

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client
        self._prompt = load_prompt("conversation_depth.txt")
        self._topics = []
        self._topic_depth = {}

    def _system_prompt(self, fallback: str) -> str:
        """优先使用外部 prompt 文件，缺失时回退到内置文案。"""
        prompt = self._prompt.strip()
        return prompt or fallback

    def suggest_follow_up(self, user_input: str, recent_turns: list[dict]) -> Optional[str]:
        """根据对话历史生成自然的追问或话题延伸。

        Args:
            user_input: 当前用户输入。
            recent_turns: 最近的对话历史。

        Returns:
            建议的追问或话题延伸文本，如果不需要则返回 None。
        """
        if not user_input.strip():
            return None

        if len(recent_turns) < 2:
            return self._generate_initial_follow_up(user_input)

        return self._generate_deepening_follow_up(user_input, recent_turns)

    def _generate_initial_follow_up(self, user_input: str) -> Optional[str]:
        """生成初始对话后的追问。"""
        prompts = [
            f"用户刚刚说：\"{user_input}\"。作为朋友，你会问什么问题来进一步了解？",
            f"对方提到：{user_input}。你可以用什么方式自然地让对方多说一点？",
            f"针对这句话：\"{user_input}\"，你会如何延续话题？",
        ]

        try:
            prompt = random.choice(prompts)
            response = self._llm.generate(
                system_prompt=self._system_prompt("你是一个善于倾听和提问的朋友。生成一个自然的问题或回应，鼓励对方继续分享。"),
                user_prompt=prompt,
                temperature=0.8,
            )
            result = response.strip()
            if result and len(result) > 5:
                return result
        except Exception as e:
            logger.debug("生成初始追问失败: %s", e)

        return self._fallback_follow_up(user_input)

    def _generate_deepening_follow_up(self, user_input: str, recent_turns: list[dict]) -> Optional[str]:
        """生成深化对话的追问。"""
        history = "\n".join([
            f"用户: {turn['question']}\n你: {turn['answer']}"
            for turn in recent_turns[-3:]
        ])

        prompt = f"""对话历史：
{history}

用户现在说：{user_input}

请分析这段对话，判断是否需要追问或延伸话题。如果需要，生成一个自然的回应；如果当前话题已经足够深入或不需要继续，返回"NO_FOLLOW_UP"。

注意：
1. 不要重复提问已经问过的问题
2. 追问要自然，不要显得生硬
3. 如果对方似乎想结束话题，就不要强行追问
"""

        try:
            response = self._llm.generate(
                system_prompt=self._system_prompt("你是一个善于倾听的朋友。根据对话历史，判断是否需要继续追问或延伸话题。"),
                user_prompt=prompt,
                temperature=0.7,
            )
            result = response.strip()
            if result and result != "NO_FOLLOW_UP" and len(result) > 5:
                return result
        except Exception as e:
            logger.debug("生成深度追问失败: %s", e)

        return None

    def _fallback_follow_up(self, user_input: str) -> Optional[str]:
        """基于关键词的回退追问策略。"""
        triggers = {
            "开心": ["听起来很开心呀！发生什么好事了？", "能跟我详细说说吗？"],
            "难过": ["怎么了？愿意和我说说吗？", "我在这儿听着呢。"],
            "工作": ["工作上遇到什么有趣的事了吗？", "最近工作顺利吗？"],
            "学习": ["在学什么新知识呀？", "学习过程中有没有什么收获？"],
            "朋友": ["和朋友相处得怎么样？", "最近和朋友们有什么活动吗？"],
            "家人": ["家里最近还好吗？", "和家人相处得愉快吗？"],
            "想": ["你在想什么呢？", "说说你的想法吧。"],
            "觉得": ["你觉得怎么样呢？", "你的看法是什么？"],
            "希望": ["你希望怎么样呢？", "说说你的期望吧。"],
            "喜欢": ["你为什么喜欢呢？", "能多说说吗？"],
            "讨厌": ["为什么讨厌呢？", "能和我说说原因吗？"],
            "最近": ["最近过得怎么样？", "最近有什么新鲜事吗？"],
            "今天": ["今天过得怎么样？", "今天有什么特别的事情吗？"],
            "明天": ["对明天有什么期待吗？", "明天打算做什么？"],
        }

        for keyword, responses in triggers.items():
            if keyword in user_input:
                return random.choice(responses)

        return None

    def generate_story_response(self, user_input: str) -> Optional[str]:
        """生成带有故事或比喻的回应。"""
        story_prompts = [
            f"用户说：\"{user_input}\"。用一个简短的小故事或比喻来回应，让回答更生动。",
            f"针对：\"{user_input}\"，分享一个相关的小故事或比喻，不要太长。",
        ]

        try:
            prompt = random.choice(story_prompts)
            response = self._llm.generate(
                system_prompt=self._system_prompt("你是一个会讲故事的朋友。用简短的故事或比喻来回应，让对话更生动有趣。"),
                user_prompt=prompt,
                temperature=0.9,
            )
            result = response.strip()
            if result and len(result) > 10:
                return result
        except Exception as e:
            logger.debug("生成故事回应失败: %s", e)

        return None

    def should_deepen_conversation(self, user_input: str, recent_turns: list[dict]) -> bool:
        """判断是否应该深化对话。"""
        text = user_input.strip()
        if len(text) < 5:
            return False

        closing_markers = (
            "先这样", "先聊到这", "不聊了", "下次再说", "回头说",
            "晚安", "拜拜", "再见", "谢谢", "感谢",
        )
        if any(marker in text for marker in closing_markers):
            return False

        if any(marker in text for marker in ("？", "?", "吗", "呢", "吧", "为什么", "怎么", "如何", "能不能", "可不可以")):
            return True

        if any(marker in text for marker in ("难过", "开心", "焦虑", "孤独", "生气", "想", "喜欢", "讨厌", "累", "压力", "迷茫")):
            return True

        if len(recent_turns) >= 5:
            return random.random() < 0.25

        if len(text) > 30:
            return random.random() < 0.55

        return random.random() < 0.35

    def analyze_topic_depth(self, topic: str) -> int:
        """分析话题深度，返回 1-5 级。"""
        if topic in self._topic_depth:
            return min(5, self._topic_depth[topic] + 1)
        return 1

    def update_topic(self, topic: str) -> None:
        """更新当前话题追踪。"""
        if topic not in self._topics:
            self._topics.append(topic)
        self._topic_depth[topic] = self._topic_depth.get(topic, 0) + 1


class ResponseVarietyEnhancer:
    """回应多样性增强器。

    通过多种方式增加回答的自然多样性。
    """

    _sentence_openings = [
        "嗯，", "其实呀，", "你知道吗，", "我觉得呢，",
        "话说回来，", "对了，", "你有没有想过，", "记得有一次，",
        "我之前也有过类似的感觉，", "比如说呢，", "有时候呀，",
        "仔细想想，", "说到这个，", "不知道你有没有发现，",
    ]

    _closing_phrases = [
        "你觉得呢？", "对吧？", "是不是这样？",
        "哈哈", "😊", "～", "呢", "呀",
    ]

    _pause_markers = ["嗯...", "让我想想...", "这个嘛...", "其实呢..."]
    _stream_safe_closings = ["你呢？", "你觉得呢？", "要是你愿意，也可以继续说说。", "我也想听听你的想法。"]

    def add_natural_opening(self, response: str) -> str:
        """为回答添加自然的开头。"""
        if response.startswith("我") or response.startswith("你"):
            if random.random() < 0.3:
                return random.choice(self._sentence_openings) + response
        return response

    def add_natural_closing(self, response: str) -> str:
        """为回答添加自然的结尾。"""
        if response.endswith("。") or response.endswith("？"):
            if random.random() < 0.4:
                return response[:-1] + random.choice(self._closing_phrases)
        elif response.endswith("！"):
            if random.random() < 0.2:
                return response + random.choice(["😊", "～"])
        return response

    def add_pause(self, response: str, position: str = "start") -> str:
        """在回答中添加停顿标记。"""
        if len(response) > 20 and random.random() < 0.2:
            if position == "start":
                return random.choice(self._pause_markers) + " " + response
            elif position == "middle":
                mid = len(response) // 2
                return response[:mid] + " " + random.choice(["嗯...", "..."]) + " " + response[mid:]
        return response

    def enhance_response(
        self,
        response: str,
        stream_safe: bool = False,
        extra_follow_up: str | None = None,
    ) -> str:
        """全面增强回答的自然度。"""
        if stream_safe:
            return self._enhance_stream_safe(response, extra_follow_up=extra_follow_up)

        response = self.add_natural_opening(response)
        response = self.add_natural_closing(response)
        response = self.add_pause(response)
        return response

    @staticmethod
    def _normalize_follow_up(text: str) -> str:
        follow_up = text.strip()
        follow_up = follow_up.lstrip("。！？!?")
        return follow_up.strip()

    def _enhance_stream_safe(self, response: str, extra_follow_up: str | None = None) -> str:
        """只做可追加到流式输出末尾的自然化处理。"""
        result = response.rstrip()
        if not result:
            return response

        if extra_follow_up:
            follow_up = self._normalize_follow_up(extra_follow_up)
            if follow_up:
                if result[-1] not in "。！？!?":
                    result += "。"
                return result + follow_up

        if result.endswith(("。", "！", "？", ".", "!", "?")) and random.random() < 0.25:
            result += random.choice(self._stream_safe_closings)

        return result