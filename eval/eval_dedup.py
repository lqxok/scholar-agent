"""跨库清洗与去重离线评测脚本。

对比三种策略在真实 8 源 990 条原始题录上的表现（以人工核验的 dedup_747.csv 为金标准）：
1. Naive Baseline：不校验伪 DOI，直接按原始 DOI + 规范化题名去重（展示中文库「硕士/博士」污染导致的灾难性误合并）；
2. Stage 1+2：严格 DOI 正则过滤 + 规范化题名精确匹配；
3. Full 3-Stage：完整三阶段（+ 高阈值预印本模糊题名匹配与正式 DOI 互斥保护）。
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scholar_agent.cleaning import (  # noqa: E402
    CSV_FIELD_SIZE_LIMIT,
    clean_doi,
    clean_papers,
    load_raw_csv,
    normalize_title,
)
from scholar_agent.dedup import (  # noqa: E402
    UnionFind,
    deduplicate_papers,
    export_dedup_csv,
)
from scholar_agent.models import RawPaper  # noqa: E402


@dataclass
class GoldGroup:
    group_id: str
    hit_count: int
    title: str
    norm_title: str
    doi: str
    sources: set[str]


def load_gold_dedup(csv_path: Path) -> list[GoldGroup]:
    csv.field_size_limit(CSV_FIELD_SIZE_LIMIT)
    gold: list[GoldGroup] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            doi, _ = clean_doi(row.get("doi") or "")
            sources = {s.strip() for s in (row.get("sources") or "").split("+") if s.strip()}
            gold.append(
                GoldGroup(
                    group_id=str(row.get("_g") or ""),
                    hit_count=int(row.get("n") or 1),
                    title=(row.get("title") or "").strip(),
                    norm_title=normalize_title(row.get("title") or ""),
                    doi=doi,
                    sources=sources,
                )
            )
    return gold


def run_naive_baseline(raw_papers: list[RawPaper]) -> list[list[int]]:
    """朴素去重基线：不做 DOI 正则校验，直接拿非空 doi 字符串与规范化题名合并。"""
    uf = UnionFind(len(raw_papers))
    doi_map: dict[str, int] = {}
    title_map: dict[str, int] = {}
    for i, p in enumerate(raw_papers):
        raw_d = (p.doi or "").strip().lower()
        t = normalize_title(p.title)
        if raw_d:
            if raw_d in doi_map:
                uf.union(doi_map[raw_d], i)
            else:
                doi_map[raw_d] = i
        if t:
            if t in title_map:
                uf.union(title_map[t], i)
            else:
                title_map[t] = i
    groups: dict[int, list[int]] = {}
    for i in range(len(raw_papers)):
        groups.setdefault(uf.find(i), []).append(i)
    return list(groups.values())


def _match_gold_coverage(
    predicted_groups: list[tuple[set[str], set[str], int]],
    gold: list[GoldGroup],
) -> dict[str, float | int]:
    """将预测分组与人工 747 金标准按（规范化题名集合 / 有效 DOI / 来源数）逐组对齐。"""
    gold_by_title = {g.norm_title: g for g in gold if g.norm_title}
    gold_by_doi = {g.doi: g for g in gold if g.doi}

    matched_gold_ids: set[str] = set()
    exact_size_matches = 0
    over_merged_groups = 0
    unmatched_pred_groups = 0

    for pred_titles, pred_dois, pred_size in predicted_groups:
        hit_golds: dict[str, GoldGroup] = {}
        for t in pred_titles:
            if t in gold_by_title:
                g = gold_by_title[t]
                hit_golds[g.group_id] = g
        for d in pred_dois:
            if d in gold_by_doi:
                g = gold_by_doi[d]
                hit_golds[g.group_id] = g

        if not hit_golds:
            unmatched_pred_groups += 1
        elif len(hit_golds) > 1:
            over_merged_groups += 1
            matched_gold_ids.update(hit_golds.keys())
        else:
            g = next(iter(hit_golds.values()))
            matched_gold_ids.add(g.group_id)
            if pred_size == g.hit_count:
                exact_size_matches += 1

    gold_total = len(gold)
    pred_total = len(predicted_groups)
    precision = exact_size_matches / pred_total if pred_total else 0.0
    recall = exact_size_matches / gold_total if gold_total else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "pred_groups": pred_total,
        "gold_groups": gold_total,
        "exact_group_matches": exact_size_matches,
        "over_merged_groups": over_merged_groups,
        "unmatched_pred_groups": unmatched_pred_groups,
        "group_precision": precision,
        "group_recall": recall,
        "group_f1": f1,
    }


def main() -> None:
    raw_path = PROJECT_ROOT / "data" / "raw" / "raw_990.csv"
    gold_path = PROJECT_ROOT / "data" / "raw" / "dedup_747.csv"
    out_csv = PROJECT_ROOT / "data" / "processed" / "dedup_cleaned.csv"
    out_report = PROJECT_ROOT / "data" / "processed" / "dedup_eval_report.md"

    raw_papers = load_raw_csv(raw_path)
    gold_groups = load_gold_dedup(gold_path)

    # 1. Naive Baseline
    naive_clusters = run_naive_baseline(raw_papers)
    naive_pred = [
        (
            {normalize_title(raw_papers[i].title) for i in cluster if raw_papers[i].title},
            {clean_doi(raw_papers[i].doi)[0] for i in cluster if clean_doi(raw_papers[i].doi)[0]},
            len({raw_papers[i].source for i in cluster if raw_papers[i].source}),
        )
        for cluster in naive_clusters
    ]
    naive_metrics = _match_gold_coverage(naive_pred, gold_groups)

    # 2. 清洗 + Stage 1+2（仅严格 DOI + 精确规范化题名）
    cleaned, clean_stats = clean_papers(raw_papers)
    s12_dedup, s12_summary = deduplicate_papers(cleaned, enable_fuzzy_title=False)
    s12_pred = [
        (
            {cleaned[i].norm_title for i in item.member_rows if cleaned[i].norm_title},
            {cleaned[i].doi for i in item.member_rows if cleaned[i].doi},
            len(item.sources),
        )
        for item in s12_dedup
    ]
    s12_metrics = _match_gold_coverage(s12_pred, gold_groups)

    # 3. 完整三阶段（+ 预印本模糊匹配）
    full_dedup, full_summary = deduplicate_papers(cleaned, enable_fuzzy_title=True)
    full_pred = [
        (
            {cleaned[i].norm_title for i in item.member_rows if cleaned[i].norm_title},
            {cleaned[i].doi for i in item.member_rows if cleaned[i].doi},
            len(item.sources),
        )
        for item in full_dedup
    ]
    full_metrics = _match_gold_coverage(full_pred, gold_groups)

    export_dedup_csv(full_dedup, out_csv)

    # 汇总异常 DOI 分布
    bad_doi_lines = "\n".join(
        f"- `{k}`：{v} 条"
        for k, v in Counter(clean_stats.invalid_doi_examples).most_common(10)
    )
    fuzzy_lines = (
        "\n".join(
            f"- 行 {a} & 行 {b}（相似度 `{sim:.3f}`）：\n  - `{ta}`\n  - `{tb}`"
            for a, b, sim, ta, tb in full_summary.fuzzy_merge_pairs
        )
        or "- 无"
    )

    report = f"""# Step 1：数据清洗与三级跨库去重离线评测报告

- 原始输入：`data/raw/raw_990.csv`（{len(raw_papers)} 条，8 个检索源）
- 人工金标准：`data/raw/dedup_747.csv`（{len(gold_groups)} 组唯一文献，合并 {len(raw_papers) - len(gold_groups)} 条重复）
- 输出产物：`data/processed/dedup_cleaned.csv`（{len(full_dedup)} 条唯一文献）

## 1. 数据清洗发现与修复

| 审计项 | 数量 | 说明 |
| --- | ---: | --- |
| 总输入记录 | {clean_stats.total_rows} | 涵盖 WoS / CNKI / IEEE / arXiv / 维普 / 万方 / 顶会 / GS |
| 过滤伪 DOI 记录 | {clean_stats.invalid_doi_filtered} | 中文库将学位类别等非 DOI 字符串写入 `doi` 列 |
| 修复异常串行/超长摘要 | {clean_stats.corrupted_abstract_fixed} | 万方导出存在 638KB 制表符串行污染摘要，已截断清洗 |
| 抢救列错位摘要（`doi` 列恢复） | {clean_stats.shifted_abstract_rescued} | 万方部分记录将完整摘要错位写入 `doi` 列、`abstract` 列只剩分类号，已自动恢复 |
| 清理 HTML 标签/残缺实体 | {clean_stats.html_cleaned_count} | 修复 `& times;` 等编码残缺与多余空白 |
| 清洗后摘要仍为空（合并前 → 合并后） | {clean_stats.empty_abstract_count} → {sum(1 for x in full_dedup if not x.abstract)} | 跨库合并自动补全了缺失摘要 |

伪 DOI 明细：
{bad_doi_lines}

## 2. 三种去重策略对比评测（以人工 747 组为金标准）

| 策略 | 产出组数 | 与金标准完全一致组数 | 误合并组数 | Group Precision | Group Recall | Group F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Baseline（无 DOI 校验 + 精确题名） | {naive_metrics['pred_groups']} | {naive_metrics['exact_group_matches']} | {naive_metrics['over_merged_groups']} | {naive_metrics['group_precision']:.2%} | {naive_metrics['group_recall']:.2%} | {naive_metrics['group_f1']:.2%} |
| Stage 1+2（有效 DOI + 规范化题名） | {s12_metrics['pred_groups']} | {s12_metrics['exact_group_matches']} | {s12_metrics['over_merged_groups']} | {s12_metrics['group_precision']:.2%} | {s12_metrics['group_recall']:.2%} | {s12_metrics['group_f1']:.2%} |
| **Full 3-Stage（+ 预印本模糊匹配）** | **{full_metrics['pred_groups']}** | **{full_metrics['exact_group_matches']}** | **{full_metrics['over_merged_groups']}** | **{full_metrics['group_precision']:.2%}** | **{full_metrics['group_recall']:.2%}** | **{full_metrics['group_f1']:.2%}** |

## 3. 完整三阶段归并明细

- Stage 1（严格 DOI 合并）：{full_summary.stage1_doi_merges} 次
- Stage 2（规范化题名精确合并）：{full_summary.stage2_title_merges} 次
- Stage 3（预印本高阈值模糊合并）：{full_summary.stage3_fuzzy_merges} 次
- 合计去重：{full_summary.duplicates_removed} 条（{full_summary.input_count} → {full_summary.output_count}）

### Stage 3 捕获的预印本/微调标题合并样本
{fuzzy_lines}
"""
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(report, encoding="utf-8")

    print(report)


if __name__ == "__main__":
    main()
