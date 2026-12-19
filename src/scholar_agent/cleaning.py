"""文献题录清洗与字段规范化模块。

解决多库（CNKI / 万方 / 维普 / WoS / IEEE / arXiv / 顶会 / GS）导出中的真实脏数据问题：
1. 伪 DOI 过滤：中文库常将学位论文的「硕士」「博士」等非 DOI 字符串写入 doi 列；
2. 异常串行摘要修复：万方等导出偶尔因未转义制表符把大段后续内容拼进 abstract（如 638KB 异常记录）；
3. 标题与摘要标准化：清理 HTML 标签/实体（如 `& times;`）、统一空白字符与标点用于跨库比对。
"""

from __future__ import annotations

import csv
import html
import re
from pathlib import Path

from .models import CleanedPaper, CleaningStats, RawPaper

# 允许读取包含超长脏字段的原始导出 CSV，再由清洗层安全裁剪
CSV_FIELD_SIZE_LIMIT = 10_000_000

# 标准 DOI 格式：以 10.<4~9位注册前缀>/<非空后缀> 开头
VALID_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
HTML_TAG_RE = re.compile(r"<[^>]+>")
YEAR_RE = re.compile(r"(19|20)\d{2}")
NON_WORD_RE = re.compile(r"[\W_]+")
BROKEN_HTML_ENTITY_RE = re.compile(r"&\s*(times|nbsp|amp|lt|gt|quot);?", re.IGNORECASE)

ENTITY_REPLACEMENTS = {
    "times": "×",
    "nbsp": " ",
    "amp": "&",
    "lt": "<",
    "gt": ">",
    "quot": '"',
}

MAX_CLEAN_ABSTRACT_CHARS = 4000


def clean_doi(raw_doi: str) -> tuple[str, str]:
    """清洗并校验 DOI。

    返回 (合法规范化 DOI, 被拒的原始非空值)。
    若原始值为「硕士」「博士」等无效占位文本，返回 ("", 原始值)。
    """
    text = (raw_doi or "").strip()
    if not text:
        return "", ""

    candidate = text.lower()
    candidate = re.sub(r"^https?://(dx\.)?doi\.org/", "", candidate)
    candidate = re.sub(r"^doi:\s*", "", candidate)
    candidate = candidate.strip().rstrip(".,;")

    if VALID_DOI_RE.match(candidate):
        return candidate, ""
    return "", text


def clean_text_markup(text: str) -> tuple[str, bool]:
    """清理 HTML 标签、残缺实体（如 `& times;`）与多余空白。"""
    original = text or ""
    if not original:
        return "", False

    cleaned = html.unescape(original)
    cleaned = BROKEN_HTML_ENTITY_RE.sub(
        lambda m: ENTITY_REPLACEMENTS.get(m.group(1).lower(), m.group(0)),
        cleaned,
    )
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, cleaned != original.strip()


def sanitize_abstract(raw_abstract: str) -> tuple[str, bool, bool]:
    """清洗摘要并修复串行污染。

    返回 (清洗后摘要, 是否触发异常串行裁剪, 是否清理过 HTML/实体)。
    """
    text = (raw_abstract or "").strip()
    if not text:
        return "", False, False

    corrupted = False
    # 若包含大量制表符（典型为 TSV/CSV 导出错位导致后续字段串入摘要），仅保留首个有效段
    if "\t" in text and (len(text) > MAX_CLEAN_ABSTRACT_CHARS or text.count("\t") >= 3):
        text = text.split("\t", 1)[0].strip()
        corrupted = True

    cleaned, markup_changed = clean_text_markup(text)
    if len(cleaned) > MAX_CLEAN_ABSTRACT_CHARS:
        cleaned = cleaned[:MAX_CLEAN_ABSTRACT_CHARS].rstrip() + "…"
        corrupted = True

    return cleaned, corrupted, markup_changed


def normalize_title(title: str) -> str:
    """将题名归一化为纯小写字母数字与汉字序列，用于跨库精确比对。"""
    cleaned, _ = clean_text_markup(title)
    return NON_WORD_RE.sub("", cleaned.lower())


def parse_year(raw_year: str) -> int | None:
    match = YEAR_RE.search(str(raw_year or ""))
    return int(match.group(0)) if match else None


def load_raw_csv(csv_path: str | Path) -> list[RawPaper]:
    """读取多库合并后的原始题录 CSV。"""
    csv.field_size_limit(CSV_FIELD_SIZE_LIMIT)
    path = Path(csv_path)
    papers: list[RawPaper] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader):
            papers.append(
                RawPaper(
                    row_index=idx,
                    source=(row.get("source") or "").strip(),
                    title=(row.get("title") or "").strip(),
                    authors=(row.get("authors") or "").strip(),
                    year=(row.get("year") or "").strip(),
                    doi=(row.get("doi") or "").strip(),
                    venue=(row.get("venue") or "").strip(),
                    abstract=row.get("abstract") or "",
                    url=(row.get("url") or "").strip(),
                )
            )
    return papers


def clean_papers(raw_papers: list[RawPaper]) -> tuple[list[CleanedPaper], CleaningStats]:
    """批量清洗原始题录，输出规范化记录与脏数据统计报告。"""
    stats = CleaningStats(total_rows=len(raw_papers))
    cleaned_list: list[CleanedPaper] = []

    for item in raw_papers:
        doi, rejected_doi = clean_doi(item.doi)
        if rejected_doi:
            stats.invalid_doi_filtered += 1
            stats.invalid_doi_examples[rejected_doi] = (
                stats.invalid_doi_examples.get(rejected_doi, 0) + 1
            )

        title, title_html_changed = clean_text_markup(item.title)
        abstract, abstract_corrupted, abs_html_changed = sanitize_abstract(item.abstract)

        # 修复万方等中文库导出列错位：真实摘要被挤进 doi 列，而 abstract 列只剩分类号或空值
        if rejected_doi and len(rejected_doi) >= 80 and len(abstract) < 60:
            rescued, rescued_corrupted, rescued_html = sanitize_abstract(rejected_doi)
            if len(rescued) > len(abstract):
                abstract = rescued
                abstract_corrupted = abstract_corrupted or rescued_corrupted
                abs_html_changed = abs_html_changed or rescued_html
                stats.shifted_abstract_rescued += 1

        if abstract_corrupted:
            stats.corrupted_abstract_fixed += 1
        if title_html_changed or abs_html_changed:
            stats.html_cleaned_count += 1
        if not abstract:
            stats.empty_abstract_count += 1

        venue, _ = clean_text_markup(item.venue)
        authors, _ = clean_text_markup(item.authors)

        cleaned_list.append(
            CleanedPaper(
                row_index=item.row_index,
                source=item.source,
                title=title,
                norm_title=normalize_title(title),
                authors=authors,
                year=parse_year(item.year),
                doi=doi,
                raw_doi_rejected=rejected_doi,
                venue=venue,
                abstract=abstract,
                abstract_sanitized=abstract_corrupted,
                url=item.url.strip(),
            )
        )

    return cleaned_list, stats
