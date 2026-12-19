"""核心数据结构定义（纯标准库 dataclass，简洁直观）。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RawPaper:
    """单条原始题录记录（来自 WoS / CNKI / IEEE / arXiv / 维普 / 万方 / 顶会 / GS）。"""

    row_index: int
    source: str
    title: str
    authors: str = ""
    year: str = ""
    doi: str = ""
    venue: str = ""
    abstract: str = ""
    url: str = ""


@dataclass
class CleanedPaper:
    """清洗与字段规范化后的单条记录。"""

    row_index: int
    source: str
    title: str
    norm_title: str
    authors: str
    year: int | None
    doi: str
    raw_doi_rejected: str
    venue: str
    abstract: str
    abstract_sanitized: bool
    url: str


@dataclass
class DedupPaper:
    """跨库去重合并后的唯一文献记录。"""

    group_id: int
    hit_count: int
    title: str
    norm_title: str
    year: int | None
    doi: str
    sources: list[str]
    authors: str
    venue: str
    abstract: str
    url: str
    member_rows: list[int] = field(default_factory=list)
    match_reasons: list[str] = field(default_factory=list)


@dataclass
class CleaningStats:
    """数据清洗审计统计，方便排查脏数据。"""

    total_rows: int = 0
    invalid_doi_filtered: int = 0
    invalid_doi_examples: dict[str, int] = field(default_factory=dict)
    corrupted_abstract_fixed: int = 0
    shifted_abstract_rescued: int = 0
    html_cleaned_count: int = 0
    empty_abstract_count: int = 0
