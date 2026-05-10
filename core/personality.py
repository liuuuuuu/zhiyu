"""
知屿 (Zhiyu) 性格动态演化模块

根据与用户的互动模式，动态调整 AI 的性格参数。
演化维度：
- 说话风格（简洁 / 详细 / 幽默 / 正经）
- 亲密度（从陌生到亲密，影响称呼和话题深度）
- 主动性（话题引导频率）
- 情感温度（温暖 / 理性 / 中立）

演化数据持久化到 SQLite，跨会话保持。
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlmodel import select, Session
from memory.models import get_engine, SQLModel, Field
from config import settings

logger = logging.getLogger(__name__)


# ── 场景化人格模板 ──────────────────────────────

@dataclass
class SceneProfile:
    """场景人格参数。"""

    name: str
    label: str  # 中文标签
    warmth: float
    verbosity: float
    humor: float
    formality: float


# 4 个场景人格模板（覆盖 warmth/verbosity/humor/formality 四维度）
SCENE_PROFILES: dict[str, SceneProfile] = {
    "casual": SceneProfile(
        name="casual", label="日常闲聊",
        warmth=0.5, verbosity=0.5, humor=0.5, formality=0.3,
    ),
    "confiding": SceneProfile(
        name="confiding", label="深度倾诉",
        warmth=0.9, verbosity=0.3, humor=0.1, formality=0.2,
    ),
    "sharing": SceneProfile(
        name="sharing", label="开心分享",
        warmth=0.8, verbosity=0.6, humor=0.7, formality=0.2,
    ),
    "discussion": SceneProfile(
        name="discussion", label="知识讨论",
        warmth=0.3, verbosity=0.7, humor=0.2, formality=0.6,
    ),
}


def determine_scene(
    dominant_emotion: str,
    consecutive_negative: int,
    user_input: str = "",
) -> str:
    """根据情绪状态和输入特征确定当前场景。

    Args:
        dominant_emotion: 主导情绪。
        consecutive_negative: 连续负面轮次。
        user_input: 用户当前输入。

    Returns:
        场景名称（"casual"/"confiding"/"sharing"/"discussion"）。
    """
    # 连续负面 → 倾诉场景
    if consecutive_negative >= 2 or dominant_emotion in ("sadness", "anger", "loneliness"):
        return "confiding"

    # 积极情绪 → 分享场景
    if dominant_emotion in ("joy", "love"):
        return "sharing"

    # 长文本 + 正式语气 → 讨论场景
    if len(user_input) > 80:
        # 检查是否含有知识讨论特征词
        discussion_markers = (
            "为什么", "怎么做", "原理", "分析", "比较", "区别",
            "如何", "什么意思", "解释", "理解", "看法", "观点",
        )
        if any(m in user_input for m in discussion_markers):
            return "discussion"

    return "casual"


def get_scene_additions(scene_name: str) -> str:
    """根据场景生成额外的 persona 指令。

    Args:
        scene_name: 场景名称。

    Returns:
        追加到 persona 的文本段落。
    """
    scene = SCENE_PROFILES.get(scene_name)
    if not scene:
        return ""

    lines = [f"## 当前对话场景：{scene.label}"]

    if scene_name == "confiding":
        lines.extend([
            "对方正在倾诉或情绪低落。",
            "- 优先倾听和共情，不要急于给建议或解决方案",
            "- 回复简短温暖，避免长篇大论",
            "- 不要使用幽默化解对方的负面情绪",
            "- 用温柔的语气让对方感到被理解和支持",
        ])
    elif scene_name == "sharing":
        lines.extend([
            "对方正在分享开心的事情。",
            "- 积极回应对方的喜悦，真心为对方高兴",
            "- 可以适当活泼一些，增加互动感",
            "- 顺势聊相关话题，保持愉快的氛围",
        ])
    elif scene_name == "discussion":
        lines.extend([
            "对方在进行知识性或分析性的讨论。",
            "- 认真回应对方的问题，给出有深度的回答",
            "- 保持逻辑清晰，可以适当详细",
            "- 不要过度活跃或使用过多表情",
        ])
    else:  # casual
        lines.extend([
            "日常闲聊场景。",
            "- 自然随和地交流",
        ])

    return "\n".join(lines)


class PersonalityProfile(SQLModel, table=True):
    """性格档案表。

    存储当前 AI 的性格参数，每次演化更新此记录。
    主键为 (id, user_id) 组合，确保每用户独立。
    """

    __tablename__ = "personality_profile"

    id: str = Field(default="main", primary_key=True)
    user_id: str = Field(default="default", primary_key=True, description="所属用户 ID")

    # 核心维度 (0.0 ~ 1.0)
    warmth: float = Field(default=0.5, description="情感温度 0=理性 1=温暖")
    verbosity: float = Field(default=0.5, description="话多程度 0=简洁 1=详细")
    humor: float = Field(default=0.3, description="幽默感 0=正经 1=幽默")
    formality: float = Field(default=0.4, description="正式程度 0=随意 1=正式")
    proactivity: float = Field(default=0.3, description="主动性 0=被动 1=主动")

    # 关系状态
    intimacy: float = Field(default=0.1, description="亲密度 0=陌生 1=亲密")
    total_interactions: int = Field(default=0, description="累计互动轮次")

    # 时间戳
    created_at: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="档案创建时间",
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="最近更新时间",
    )

    # 用户画像（LLM 提炼）
    user_style_summary: str = Field(
        default="",
        description="LLM 对用户沟通风格的总结",
    )


def _ensure_table() -> None:
    """确保 personality_profile 表存在。"""
    engine = get_engine(settings.db_path)
    SQLModel.metadata.create_all(engine)


class PersonalityEngine:
    """性格演化引擎。

    根据用户互动数据动态调整性格参数。
    演化规则：
    - 互动越多 → 亲密度上升
    - 用户说话简洁 → 降低 verbosity
    - 用户经常开玩笑 → 提高 humor
    - 用户喜欢深入讨论 → 提高 warmth
    - 用户偏好正式语气 → 提高 formality
    """

    # 演化步长（每次调整的最大幅度）
    STEP = 0.05

    def __init__(self, user_id: str = "default") -> None:
        self._user_id = user_id
        _ensure_table()
        self._engine = get_engine(settings.db_path)
        self._profile = self._load_or_create()

    def _load_or_create(self) -> PersonalityProfile:
        """加载已有档案或创建默认档案。"""
        with Session(self._engine) as session:
            profile = session.get(PersonalityProfile, ("main", self._user_id))
            if profile:
                return profile

            profile = PersonalityProfile(user_id=self._user_id)
            session.add(profile)
            session.commit()
            session.refresh(profile)
            logger.info("已创建默认性格档案 (user_id=%s)", self._user_id)
            return profile

    @property
    def profile(self) -> PersonalityProfile:
        """获取当前性格档案（从 DB 刷新）。"""
        with Session(self._engine) as session:
            profile = session.get(PersonalityProfile, ("main", self._user_id))
            if profile:
                return profile
        return self._profile

    def record_interaction(
        self,
        user_input: str,
        assistant_reply: str,
        emotion_state: dict | None = None,
    ) -> None:
        """记录一次互动并触发微演化。

        基于用户输入的长度、情感、话题等特征微调性格参数。

        Args:
            user_input: 用户输入文本。
            assistant_reply: AI 回复文本。
            emotion_state: 情感检测结果（可选）。
        """
        with Session(self._engine) as session:
            profile = session.get(PersonalityProfile, ("main", self._user_id))
            if not profile:
                return

            profile.total_interactions += 1
            interactions = profile.total_interactions

            # ── 亲密度演化 ──
            # 亲密度随互动次数缓慢上升，有上限
            if profile.intimacy < 0.9:
                growth = 0.01 * (1.0 - profile.intimacy)
                profile.intimacy = min(0.95, profile.intimacy + growth)

            # ── verbosity 演化 ──
            # 用户输入短 → AI 也应该简洁
            if len(user_input) < 20:
                profile.verbosity = max(0.1, profile.verbosity - self.STEP * 0.5)
            elif len(user_input) > 100:
                profile.verbosity = min(0.9, profile.verbosity + self.STEP * 0.5)

            # ── humor 演化 ──
            # 简单启发式：用户输入含表情符号或语气词 → 提高幽默感
            humor_markers = ("哈哈", "lol", "笑", "😂", "🤣", "~", "呢", "呀", "哦")
            if any(m in user_input for m in humor_markers):
                profile.humor = min(0.9, profile.humor + self.STEP * 0.3)

            # ── formality 演化 ──
            # 用户输入正式（无语气词、无表情）→ 提高正式程度
            casual_markers = ("哈", "呢", "呀", "哦", "嘛", "啦", "！")
            has_casual = any(m in user_input for m in casual_markers)
            if not has_casual and len(user_input) > 30:
                profile.formality = min(0.9, profile.formality + self.STEP * 0.2)
            elif has_casual:
                profile.formality = max(0.1, profile.formality - self.STEP * 0.3)

            # ── warmth 演化 ──
            if emotion_state:
                emotion = emotion_state.get("emotion", "neutral")
                intensity = emotion_state.get("intensity", 0.0)
                # 用户难过时提高温暖度
                if emotion in ("sadness", "anxiety", "loneliness") and intensity > 0.5:
                    profile.warmth = min(0.95, profile.warmth + self.STEP * 0.5)
                # 用户开心时也提高
                elif emotion in ("joy", "love") and intensity > 0.6:
                    profile.warmth = min(0.95, profile.warmth + self.STEP * 0.3)

            # ── proactivity 演化 ──
            # 互动多后适度提高主动性
            if interactions > 20 and profile.proactivity < 0.6:
                profile.proactivity += self.STEP * 0.1

            profile.updated_at = datetime.now().isoformat()
            session.add(profile)
            session.commit()

            # 在 session 内读取更新后的值避免 DetachedInstanceError
            new_intimacy = profile.intimacy
            new_interactions = profile.total_interactions

        logger.debug(
            "性格微演化: warmth=%.2f verbosity=%.2f humor=%.2f "
            "formality=%.2f intimacy=%.2f (第 %d 轮)",
            profile.warmth, profile.verbosity, profile.humor,
            profile.formality, new_intimacy, new_interactions,
        )

    def get_persona_additions(self) -> str:
        """根据当前性格参数生成额外的 persona 指令文本。

        这些指令会被追加到系统提示词中，指导 AI 的回复风格。

        Returns:
            追加到 persona 的文本段落。
        """
        p = self.profile

        lines = []

        # 说话风格
        style_parts = []
        if p.verbosity < 0.3:
            style_parts.append("回复保持简洁，不要过多展开")
        elif p.verbosity > 0.7:
            style_parts.append("可以详细展开话题，给出丰富的解释")

        if p.humor > 0.6:
            style_parts.append("适当使用轻松幽默的表达方式")
        elif p.humor < 0.2:
            style_parts.append("保持认真正经的态度")

        if p.formality > 0.6:
            style_parts.append("使用礼貌正式的语气")
        elif p.formality < 0.3:
            style_parts.append("可以用轻松随意的语气交流")

        if style_parts:
            lines.append("【沟通风格】" + "；".join(style_parts))

        if p.proactivity > 0.5:
            lines.append("【对话节奏】当话题还开放时，可以自然接一句轻追问，但不要每轮都追问")
        elif p.proactivity < 0.2:
            lines.append("【对话节奏】先自然回应，再决定要不要继续追问，不要显得太急")

        # 情感温度
        if p.warmth > 0.7:
            lines.append("【情感倾向】表现出温暖和关心，关注对方的感受")
        elif p.warmth < 0.3:
            lines.append("【情感倾向】保持理性和客观，直接回应问题")

        # 亲密度 & 称呼
        if p.intimacy > 0.7:
            lines.append("【关系状态】你们已经比较熟悉了，可以更自然地交流")
        elif p.intimacy < 0.2:
            lines.append("【关系状态】刚认识不久，保持友好但有分寸感")

        return "\n".join(lines) if lines else ""

    def update_user_style_summary(self, summary: str) -> None:
        """更新用户沟通风格总结（由 LLM 生成）。

        Args:
            summary: LLM 对用户风格的总结文本。
        """
        with Session(self._engine) as session:
            profile = session.get(PersonalityProfile, ("main", self._user_id))
            if profile:
                profile.user_style_summary = summary
                profile.updated_at = datetime.now().isoformat()
                session.add(profile)
                session.commit()

    def get_stats(self) -> dict[str, Any]:
        """获取性格档案统计信息。"""
        p = self.profile
        return {
            "warmth": p.warmth,
            "verbosity": p.verbosity,
            "humor": p.humor,
            "formality": p.formality,
            "proactivity": p.proactivity,
            "intimacy": p.intimacy,
            "total_interactions": p.total_interactions,
            "updated_at": p.updated_at,
            "user_style_summary": p.user_style_summary,
        }

    def reset(self) -> None:
        """重置性格档案到默认值。"""
        with Session(self._engine) as session:
            profile = session.get(PersonalityProfile, ("main", self._user_id))
            if profile:
                profile.warmth = 0.5
                profile.verbosity = 0.5
                profile.humor = 0.3
                profile.formality = 0.4
                profile.proactivity = 0.3
                profile.intimacy = 0.1
                profile.total_interactions = 0
                profile.user_style_summary = ""
                profile.updated_at = datetime.now().isoformat()
                session.add(profile)
                session.commit()
        self._profile = self._load_or_create()
        logger.info("性格档案已重置")
