"""三级跨库去重引擎。

按「精准优先、严控误合并」原则执行三阶段并查集（Union-Find）归并：
- Stage 1（严格 DOI 匹配）：经正则校验后的规范 DOI 完全一致即合并；
- Stage 2（规范化题名匹配）：去标点/空白/大小写后的完整题名完全一致即合并；
- Stage 3（预印本与正式版模糊匹配）：题名相似度 >= 0.92 且发表年份差 <= 1，
  专用于捕获预印本与期刊正式版仅微调 1~2 个单词的同一成果（如 SSRN/arXiv vs 期刊版）。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from .models import CleanedPaper, DedupPaper

# 合并多源记录时的字段主来源优先级（信息完整度优先）
SOURCE_PRIORITY = {
    "WoS": 1,
    "IEEE": 2,
    "CNKI": 3,
    "顶会": 4,
    "arXiv": 5,
    "万方": 6,
    "维普": 7,
    "GS": 8,
}


class UnionFind:
    """并查集，用于稳定维护跨库等价文献组。"""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        # 始终保留较小行号作为组代表，保证结果确定性
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb
        return True


@dataclass
class DedupSummary:
    """去重过程分阶段统计。"""

    input_count: int
    output_count: int
    duplicates_removed: int
    stage1_doi_merges: int
    stage2_title_merges: int
    stage3_fuzzy_merges: int
    fuzzy_merge_pairs: list[tuple[int, int, float, str, str]]


def _years_compatible(y1: int | None, y2: int | None, max_gap: int = 1) -> bool:
    if y1 is None or y2 is None:
        return True
    return abs(y1 - y2) <= max_gap


def _is_preprint_doi(doi: str) -> bool:
    lowered = doi.lower()
    return (
        not lowered
        or "arxiv" in lowered
        or "ssrn" in lowered
        or "10.48550/" in lowered
        or "10.2139/" in lowered
    )


def _select_best_doi(members: list[CleanedPaper]) -> str:
    valid_dois = [m.doi for m in members if m.doi]
    if not valid_dois:
        return ""
    # 优先选正式出版 DOI，其次选预印本 DOI
    formal = [d for d in valid_dois if not _is_preprint_doi(d)]
    return formal[0] if formal else valid_dois[0]


def _select_best_abstract(members: list[CleanedPaper]) -> str:
    candidates = [m.abstract for m in members if m.abstract]
    if not candidates:
        return ""
    # 优先选非异常裁剪且信息更完整的摘要
    clean_candidates = [m.abstract for m in members if m.abstract and not m.abstract_sanitized]
    pool = clean_candidates or candidates
    return max(pool, key=len)


def _select_primary_record(members: list[CleanedPaper]) -> CleanedPaper:
    return min(
        members,
        key=lambda m: (
            SOURCE_PRIORITY.get(m.source, 99),
            0 if (m.doi and not _is_preprint_doi(m.doi)) else 1,
            -len(m.abstract),
            m.row_index,
        ),
    )


def deduplicate_papers(
    papers: list[CleanedPaper],
    *,
    enable_doi: bool = True,
    enable_exact_title: bool = True,
    enable_fuzzy_title: bool = True,
    fuzzy_threshold: float = 0.92,
    min_fuzzy_title_len: int = 20,
) -> tuple[list[DedupPaper], DedupSummary]:
    """执行三级跨库去重并返回合并后的唯一文献列表与统计信息。"""
    n = len(papers)
    uf = UnionFind(n)
    edge_reasons: dict[int, set[str]] = {i: set() for i in range(n)}

    stage1_merges = 0
    stage2_merges = 0
    stage3_merges = 0
    fuzzy_pairs: list[tuple[int, int, float, str, str]] = []

    # Stage 1: 严格 DOI 匹配
    if enable_doi:
        doi_index: dict[str, int] = {}
        for i, p in enumerate(papers):
            if not p.doi:
                continue
            if p.doi in doi_index:
                if uf.union(doi_index[p.doi], i):
                    stage1_merges += 1
                    edge_reasons[i].add("doi_exact")
            else:
                doi_index[p.doi] = i

    # Stage 2: 规范化题名精确匹配
    if enable_exact_title:
        title_index: dict[str, int] = {}
        for i, p in enumerate(papers):
            if not p.norm_title:
                continue
            if p.norm_title in title_index:
                if uf.union(title_index[p.norm_title], i):
                    stage2_merges += 1
                    edge_reasons[i].add("title_exact")
            else:
                title_index[p.norm_title] = i

    # Stage 3: 高阈值模糊题名匹配（仅对不同组、长度充足、年份兼容的候选执行）
    if enable_fuzzy_title:
        # 提取每个当前组的代表，避免 O(n^2) 重复比对同组记录
        rep_indices = sorted({uf.find(i) for i in range(n)})
        for pos_a in range(len(rep_indices)):
            idx_a = rep_indices[pos_a]
            pa = papers[idx_a]
            ta = pa.norm_title
            if len(ta) < min_fuzzy_title_len:
                continue
            for pos_b in range(pos_a + 1, len(rep_indices)):
                idx_b = rep_indices[pos_b]
                if uf.find(idx_a) == uf.find(idx_b):
                    continue
                pb = papers[idx_b]
                tb = pb.norm_title
                if len(tb) < min_fuzzy_title_len:
                    continue
                if not _years_compatible(pa.year, pb.year, max_gap=1):
                    continue
                # 快速长度上界剪枝，显著提速
                len_ratio = min(len(ta), len(tb)) / max(len(ta), len(tb))
                if len_ratio < fuzzy_threshold:
                    continue
                # 若两者都有互不相同的正式出版 DOI，绝不误合并
                if (
                    pa.doi
                    and pb.doi
                    and pa.doi != pb.doi
                    and not _is_preprint_doi(pa.doi)
                    and not _is_preprint_doi(pb.doi)
                ):
                    continue

                sim = SequenceMatcher(None, ta, tb).ratio()
                if sim >= fuzzy_threshold:
                    if uf.union(idx_a, idx_b):
                        stage3_merges += 1
                        edge_reasons[idx_b].add(f"title_fuzzy({sim:.3f})")
                        fuzzy_pairs.append((idx_a, idx_b, sim, pa.title, pb.title))

    # 汇总每个去重组并合成最优字段
    grouped: dict[int, list[CleanedPaper]] = {}
    for i, p in enumerate(papers):
        grouped.setdefault(uf.find(i), []).append(p)

    deduped: list[DedupPaper] = []
    for group_no, root in enumerate(sorted(grouped.keys()), start=1):
        members = grouped[root]
        primary = _select_primary_record(members)
        sources = sorted(
            {m.source for m in members if m.source},
            key=lambda s: (SOURCE_PRIORITY.get(s, 99), s),
        )
        reasons = sorted({r for m in members for r in edge_reasons[m.row_index]})
        years = [m.year for m in members if m.year is not None]
        best_year = primary.year if primary.year is not None else (max(years) if years else None)
        best_url = primary.url or next((m.url for m in members if m.url), "")
        best_authors = primary.authors or next((m.authors for m in members if m.authors), "")
        best_venue = primary.venue or next((m.venue for m in members if m.venue), "")

        deduped.append(
            DedupPaper(
                group_id=group_no,
                hit_count=len(members),
                title=primary.title,
                norm_title=primary.norm_title,
                year=best_year,
                doi=_select_best_doi(members),
                sources=sources,
                authors=best_authors,
                venue=best_venue,
                abstract=_select_best_abstract(members),
                url=best_url,
                member_rows=[m.row_index for m in members],
                match_reasons=reasons,
            )
        )

    summary = DedupSummary(
        input_count=n,
        output_count=len(deduped),
        duplicates_removed=n - len(deduped),
        stage1_doi_merges=stage1_merges,
        stage2_title_merges=stage2_merges,
        stage3_fuzzy_merges=stage3_merges,
        fuzzy_merge_pairs=fuzzy_pairs,
    )
    return deduped, summary


def export_dedup_csv(deduped: list[DedupPaper], output_path: str | Path) -> Path:
    """导出标准化后的跨库去重结果 CSV。"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "group_id",
        "hit_count",
        "title",
        "year",
        "doi",
        "sources",
        "authors",
        "venue",
        "abstract",
        "url",
        "match_reasons",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in deduped:
            writer.writerow(
                {
                    "group_id": item.group_id,
                    "hit_count": item.hit_count,
                    "title": item.title,
                    "year": item.year or "",
                    "doi": item.doi,
                    "sources": "+".join(item.sources),
                    "authors": item.authors,
                    "venue": item.venue,
                    "abstract": item.abstract,
                    "url": item.url,
                    "match_reasons": ";".join(item.match_reasons),
                }
            )
    return path
