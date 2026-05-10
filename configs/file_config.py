"""文件处理配置。"""

from dataclasses import dataclass, field


@dataclass
class FileConfig:
    """文件上传、解析和防幻觉问答的配置。"""

    max_file_size_mb: int = 10
    file_content_max_chars: int = 8000
    file_content_token_budget: int = 6000
    file_followup_sticky_rounds: int = 6
    file_grounding_top_k: int = 6
    file_grounding_min_evidence: int = 2
    file_grounding_quote_max_chars: int = 120
