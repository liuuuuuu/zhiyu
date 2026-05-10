"""记忆系统配置。"""

from dataclasses import dataclass, field


@dataclass
class MemoryConfig:
    """记忆系统配置：短期/长期记忆、ChromaDB、Token 预算。"""

    # 存储路径
    db_path: str = "data/zhiyu.db"
    chroma_persist_dir: str = "data/chroma_data"

    # 短期记忆
    short_term_max_rounds: int = 20

    # 长期记忆
    long_term_token_budget: int = 2000
    chroma_top_k: int = 10
    chroma_similarity_threshold: float = 0.85

    # Token 预算分配
    system_prompt_token_budget: int = 500
    short_term_token_budget: int = 4000
    user_input_token_budget: int = 1000

    # 记忆写入
    write_every_n_rounds: int = 5
    importance_threshold: float = 0.5
