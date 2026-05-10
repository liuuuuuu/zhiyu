"""Pipeline 框架测试。"""

from unittest.mock import MagicMock

import pytest

from core.pipeline import PipelineContext, PipelineStep, Pipeline


class _SimpleStep(PipelineStep):
    """测试用简单步骤：将输入转为大写。"""
    name = "simple_test"
    priority = 10

    def execute(self, ctx):
        ctx.user_input = ctx.user_input.upper()
        return ctx


class _FailingStep(PipelineStep):
    """测试用失败步骤：抛出异常。"""
    name = "failing"
    priority = 20

    def execute(self, ctx):
        raise RuntimeError("step failure")


class _SkippableStep(PipelineStep):
    """测试用可跳过步骤。"""
    name = "skippable"
    priority = 30

    def __init__(self):
        self._skip = True

    def execute(self, ctx):
        ctx.user_input = "should_not_run"
        return ctx

    def should_skip(self, ctx):
        return self._skip

    def set_skip(self, v):
        self._skip = v


class TestPipelineContext:
    """PipelineContext 测试。"""

    def test_default_values(self):
        ctx = PipelineContext()
        assert ctx.user_input == ""
        assert ctx.user_id == "default"
        assert ctx.file_paths == []
        assert ctx.file_contents == []
        assert ctx.retrieved_memories == []

    def test_custom_values(self):
        ctx = PipelineContext(
            user_input="hello",
            user_id="alice",
            round_count=5,
        )
        assert ctx.user_input == "hello"
        assert ctx.user_id == "alice"
        assert ctx.round_count == 5


class TestPipeline:
    """Pipeline 编排器测试。"""

    def test_add_step_orders_by_priority(self):
        pipeline = Pipeline()
        pipeline.add_step(_SimpleStep())  # priority 10
        pipeline.add_step(_FailingStep())  # priority 20
        assert pipeline.step_names == ["simple_test", "failing"]

    def test_remove_step(self):
        pipeline = Pipeline([_SimpleStep()])
        pipeline.remove_step("simple_test")
        assert len(pipeline.step_names) == 0

    def test_run_executes_steps(self):
        pipeline = Pipeline([_SimpleStep()])
        ctx = PipelineContext(user_input="hello")
        result = pipeline.run(ctx)
        assert result.user_input == "HELLO"

    def test_run_continues_after_step_failure(self):
        """单步失败不应阻断整个管道。"""
        pipeline = Pipeline([_SimpleStep(), _FailingStep()])
        ctx = PipelineContext(user_input="hello")
        result = pipeline.run(ctx)
        # simple_test 仍然执行了
        assert result.user_input == "HELLO"

    def test_skip_step(self):
        step = _SkippableStep()
        pipeline = Pipeline([step])
        ctx = PipelineContext(user_input="hello")
        result = pipeline.run(ctx)
        assert result.user_input == "hello"  # 跳过，未被修改

        step.set_skip(False)
        result = pipeline.run(ctx)
        assert result.user_input == "should_not_run"

    def test_get_step(self):
        step = _SimpleStep()
        pipeline = Pipeline([step])
        assert pipeline.get_step("simple_test") is step
        assert pipeline.get_step("nonexistent") is None


class TestFileParsingStep:
    """FileParsingStep 测试。"""

    def test_skip_when_no_file_paths(self, mock_settings):
        from core.pipeline_steps import FileParsingStep

        step = FileParsingStep(mock_settings)
        ctx = PipelineContext(user_input="hello", file_paths=[])
        assert step.should_skip(ctx) is True

    def test_parses_valid_file(self, mock_settings, tmp_path):
        from core.pipeline_steps import FileParsingStep

        test_file = tmp_path / "test.txt"
        test_file.write_text("hello world", encoding="utf-8")

        step = FileParsingStep(mock_settings)
        ctx = PipelineContext(
            user_input="what's in the file?",
            file_paths=[str(test_file)],
        )
        result = step.execute(ctx)
        assert "[分享文件:" in result.user_input
        assert len(result.file_contents) == 1


class TestEmotionDetectionStep:
    """EmotionDetectionStep 测试。"""

    def test_detects_emotion(self):
        from core.pipeline_steps import EmotionDetectionStep

        mock_detector = MagicMock()
        mock_state = MagicMock()
        mock_state.emotion = "joy"
        mock_state.intensity = 0.8
        mock_detector.detect.return_value = mock_state
        mock_detector.get_guidance.return_value = "be cheerful"

        step = EmotionDetectionStep(mock_detector)
        ctx = PipelineContext(user_input="i'm happy")
        result = step.execute(ctx)

        assert result.emotion_state is mock_state
        assert result.emotion_guidance == "be cheerful"


class TestPipelineIntegration:
    """管道集成测试。"""

    def test_empty_pipeline(self):
        pipeline = Pipeline()
        ctx = PipelineContext(user_input="test")
        result = pipeline.run(ctx)
        assert result.user_input == "test"
