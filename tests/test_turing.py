"""
知屿 (Zhiyu) 图灵测试验证模块

测试对话自然度、情感响应、话题连贯性等图灵测试相关特性。
"""

import pytest
from unittest.mock import Mock, MagicMock
from core.conversation_depth import ResponseVarietyEnhancer, ConversationDepthEnhancer


class TestResponseVarietyEnhancer:
    """测试回应多样性增强器。"""

    def test_add_natural_opening(self):
        """测试添加自然开头。"""
        enhancer = ResponseVarietyEnhancer()
        
        # 设置随机种子确保可测试
        import random
        random.seed(42)
        
        response = enhancer.add_natural_opening("你今天过得怎么样？")
        # 应该保持原样（不以我/你开头）
        assert response == "你今天过得怎么样？"
        
        response = enhancer.add_natural_opening("我觉得今天天气很好。")
        # 有30%概率添加开头
        # 验证语义不变，开头是有效的
        assert "我觉得今天天气很好。" in response
        # 开头应该在预定义的列表中或保持原样
        assert response == "我觉得今天天气很好。" or any(
            response.startswith(opening) for opening in enhancer._sentence_openings
        )

    def test_add_natural_closing(self):
        """测试添加自然结尾。"""
        enhancer = ResponseVarietyEnhancer()
        
        import random
        random.seed(100)
        
        response = enhancer.add_natural_closing("今天天气很好。")
        # 有40%概率添加结尾
        assert response.endswith(("。", "？", "！", "呢", "呀", "哈哈", "😊", "～"))

    def test_add_pause(self):
        """测试添加停顿标记。"""
        enhancer = ResponseVarietyEnhancer()
        
        import random
        random.seed(200)
        
        response = enhancer.add_pause("这是一个很长的回答，需要考虑如何自然地表达。")
        # 有20%概率添加停顿
        assert len(response) >= len("这是一个很长的回答，需要考虑如何自然地表达。")

    def test_enhance_response(self):
        """测试全面增强回答。"""
        enhancer = ResponseVarietyEnhancer()
        
        import random
        random.seed(300)
        
        original = "今天天气很好。"
        enhanced = enhancer.enhance_response(original)
        
        # 增强后的回答应该保持语义不变，但可能添加了开头、结尾或停顿
        assert "今天天气很好" in enhanced
        assert len(enhanced) >= len(original)


class TestConversationDepthEnhancer:
    """测试对话深度增强器。"""

    def test_should_not_deepen_on_closing_cue(self):
        llm_client = Mock()
        enhancer = ConversationDepthEnhancer(llm_client)

        assert enhancer.should_deepen_conversation("先这样吧，今天就聊到这儿", []) is False
        assert enhancer.should_deepen_conversation("我今天有点难过", []) is True

    def test_fallback_follow_up_with_trigger(self):
        """测试基于关键词的回退追问。"""
        llm_client = Mock()
        enhancer = ConversationDepthEnhancer(llm_client)
        
        # 测试包含触发词的输入
        result = enhancer._fallback_follow_up("今天很开心！")
        assert result is not None
        assert result in ["听起来很开心呀！发生什么好事了？", "能跟我详细说说吗？"]
        
        result = enhancer._fallback_follow_up("工作上遇到了一些问题")
        assert result is not None
        assert "工作" in result

    def test_fallback_follow_up_without_trigger(self):
        """测试不包含触发词的输入。"""
        llm_client = Mock()
        enhancer = ConversationDepthEnhancer(llm_client)
        
        # 使用一个不包含任何触发词的输入
        result = enhancer._fallback_follow_up("苹果是红色的")
        assert result is None

    def test_should_deepen_conversation(self):
        """测试是否应该深化对话。"""
        llm_client = Mock()
        enhancer = ConversationDepthEnhancer(llm_client)
        
        import random
        random.seed(500)
        
        # 短输入不应深化
        assert not enhancer.should_deepen_conversation("嗨", [])
        
        # 较长输入有50%概率深化
        result = enhancer.should_deepen_conversation("今天我去了公园，看到了很多漂亮的花。", [])
        assert isinstance(result, bool)


class TestTuringTestScenarios:
    """测试图灵测试场景。"""

    def test_stream_safe_follow_up_appends_suffix(self):
        enhancer = ResponseVarietyEnhancer()

        result = enhancer.enhance_response(
            "今天过得还不错。",
            stream_safe=True,
            extra_follow_up="你呢？",
        )

        assert result.startswith("今天过得还不错。")
        assert result.endswith("你呢？")

    def test_response_diversity(self):
        """测试回答多样性。"""
        enhancer = ResponseVarietyEnhancer()
        
        import random
        responses = []
        
        # 生成多个相同输入的回答
        for i in range(10):
            random.seed(i * 100)
            response = enhancer.enhance_response("你好")
            responses.append(response)
        
        # 确保有一定的多样性
        unique_responses = set(responses)
        assert len(unique_responses) >= 3, f"回答多样性不足: {unique_responses}"

    def test_emotion_awareness(self):
        """测试情感感知能力。"""
        # 模拟情感检测
        from core.emotion import EmotionState
        
        state = EmotionState("sadness", 0.7, "工作不顺心")
        assert state.is_nontrivial
        assert state.emotion == "sadness"
        assert state.intensity == 0.7

    def test_context_retention(self):
        """测试上下文保持能力。"""
        # 模拟短期记忆
        from memory.short_term import ShortTermMemory
        
        stm = ShortTermMemory(max_rounds=10)
        stm.add_turn("我叫小明", "你好小明，很高兴认识你！")
        stm.add_turn("我喜欢打篮球", "哇，打篮球很有趣呢！")
        
        turns = stm.get_recent_turns()
        assert len(turns) == 2
        assert turns[0]["question"] == "我叫小明"
        assert turns[1]["question"] == "我喜欢打篮球"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])