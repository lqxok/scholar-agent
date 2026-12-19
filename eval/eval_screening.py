"""A/B/C/D 文献筛选 Agent 离线对比评测脚本（基于人工核验的 dedup_747.csv 金标准）。

公平对比三组方案在同批真实论文（标题 + 摘要）上的 A 类核心文献识别效果：
1. Baseline：单轮朴素 Prompt（仅简短说明 A/C/D，不拆解研究对象与模型角色，无二轮复核）；
2. Two-Round Agent（全自动）：四级判定锚点初筛 + 二轮三问核查（B 类按保守/自动兜底计为非 A）；
3. Two-Round Agent + HITL（人机协同）：仅将二轮后仍存疑的 B 类交由人工裁定（模拟使用人工金标准），
   同时统计「人工阅读量节省率 = 1 - 转人工篇数 / 总篇数」。

用法：
  # 分层抽样 60 篇快速评测（约 1 分钟、成本极低，按 A/C/D 比例并优先覆盖难边界 B 类样本）
  .venv\\Scripts\\python.exe eval\\eval_screening.py --sample 60 --workers 6

  # 全量 747 篇完整评测（带 JSONL 断点缓存，中断可续跑）
  .venv\\Scripts\\python.exe eval\\eval_screening.py --all --workers 6
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scholar_agent.cleaning import CSV_FIELD_SIZE_LIMIT  # noqa: E402
from scholar_agent.llm import OpenAICompatibleLLM, StructuredLLM  # noqa: E402
from scholar_agent.screening_agent import (  # noqa: E402
    build_screening_agent_graph,
    resume_screening_review,
    screen_single_baseline,
)


def load_gold_747(csv_path: Path) -> list[dict]:
    """读取人工精标的 dedup_747.csv，并补充清洗后摘要兜底。"""
    csv.field_size_limit(CSV_FIELD_SIZE_LIMIT)
    rows: list[dict] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "paper_id": str(row["_g"]).strip(),
                    "title": (row.get("title") or "").strip(),
                    "year": (row.get("year") or "").strip(),
                    "doi": (row.get("doi") or "").strip(),
                    "sources": (row.get("sources") or "").strip(),
                    "abstract": (row.get("abstract") or "").strip(),
                    "gold_pre": (row.get("final_pre") or "").strip().upper(),
                    "gold": (row.get("final_current") or "").strip().upper(),
                }
            )
    return rows


def stratified_sample(papers: list[dict], sample_size: int, seed: int = 42) -> list[dict]:
    """按 A / C / D 真实分布分层抽样，同时确保涵盖一定比例曾为 B 类的难边界样本。"""
    if sample_size >= len(papers):
        return list(papers)

    rng = random.Random(seed)
    by_label = {"A": [], "C": [], "D": []}
    for p in papers:
        by_label.setdefault(p["gold"], []).append(p)

    # 保证核心 A 类至少占 ~25%（不低于 15 篇），以便稳定评估 Recall/Precision
    n_a = min(len(by_label["A"]), max(15, round(sample_size * 0.25)))
    remaining = sample_size - n_a
    n_c = min(len(by_label["C"]), round(remaining * 0.55))
    n_d = min(len(by_label["D"]), remaining - n_c)

    def _pick_with_hard_boundary(pool: list[dict], k: int) -> list[dict]:
        hard = [x for x in pool if x["gold_pre"] == "B"]
        easy = [x for x in pool if x["gold_pre"] != "B"]
        rng.shuffle(hard)
        rng.shuffle(easy)
        take_hard = min(len(hard), max(1, round(k * 0.3))) if hard else 0
        chosen = hard[:take_hard] + easy[: k - take_hard]
        if len(chosen) < k:
            chosen.extend(hard[take_hard : k - len(chosen) + take_hard])
        return chosen[:k]

    selected = (
        _pick_with_hard_boundary(by_label["A"], n_a)
        + _pick_with_hard_boundary(by_label["C"], n_c)
        + _pick_with_hard_boundary(by_label["D"], n_d)
    )
    selected.sort(key=lambda x: int(x["paper_id"]))
    return selected


def compute_a_metrics(
    papers: list[dict],
    predictions: dict[str, dict],
    *,
    treat_b_as_a: bool = False,
) -> dict:
    """计算 A 类核心文献识别的 Precision / Recall / F1 以及三分类总准确率。"""
    tp = fp = fn = tn = 0
    exact_3class = 0
    false_positives: list[dict] = []
    false_negatives: list[dict] = []

    for p in papers:
        pid = p["paper_id"]
        gold = p["gold"]
        pred = predictions[pid]["label"]
        pred_is_a = (pred == "A") or (treat_b_as_a and pred == "B")
        gold_is_a = gold == "A"

        if pred == gold:
            exact_3class += 1

        if pred_is_a and gold_is_a:
            tp += 1
        elif pred_is_a and not gold_is_a:
            fp += 1
            false_positives.append(
                {
                    "paper_id": pid,
                    "title": p["title"],
                    "gold": gold,
                    "gold_pre": p["gold_pre"],
                    "pred": pred,
                    "reason": predictions[pid].get("reason", ""),
                }
            )
        elif not pred_is_a and gold_is_a:
            fn += 1
            false_negatives.append(
                {
                    "paper_id": pid,
                    "title": p["title"],
                    "gold": gold,
                    "gold_pre": p["gold_pre"],
                    "pred": pred,
                    "reason": predictions[pid].get("reason", ""),
                }
            )
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    acc = exact_3class / len(papers) if papers else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_3class_acc": acc,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def _load_jsonl_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    data: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                obj = json.loads(line)
                data[str(obj["paper_id"])] = obj
    return data


def run_baseline_batch(
    papers: list[dict],
    llm: StructuredLLM,
    *,
    cache_path: Path,
    max_workers: int = 4,
) -> dict[str, dict]:
    cached = _load_jsonl_cache(cache_path)
    results: dict[str, dict] = {}
    todo: list[dict] = []
    for p in papers:
        if p["paper_id"] in cached:
            results[p["paper_id"]] = cached[p["paper_id"]]
        else:
            todo.append(p)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if todo:
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futures = {pool.submit(screen_single_baseline, p, llm): p for p in todo}
            for fut in as_completed(futures):
                rec = fut.result()
                results[rec["paper_id"]] = rec
                with cache_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return results


def evaluate_screening(
    papers: list[dict],
    llm: StructuredLLM,
    *,
    cache_dir: Path,
    report_path: Path,
    max_workers: int = 4,
    model_name: str = "unknown",
) -> dict:
    """运行 Baseline vs Two-Round Agent vs Two-Round + HITL 评测并输出 Markdown 报告。"""
    t0 = time.perf_counter()

    # 1. Baseline（单轮简单 Prompt）
    baseline_cache = cache_dir / "eval_cache_baseline.jsonl"
    baseline_preds = run_baseline_batch(
        papers, llm, cache_path=baseline_cache, max_workers=max_workers
    )
    baseline_metrics = compute_a_metrics(papers, baseline_preds)

    # 2. 两轮分层筛选 Agent（带 LangGraph Checkpointer + HITL）
    r1_cache = cache_dir / "eval_cache_round1.jsonl"
    r2_cache = cache_dir / "eval_cache_round2.jsonl"
    graph = build_screening_agent_graph(
        llm=llm,
        checkpoint_path=None,
        round1_cache_path=r1_cache,
        round2_cache_path=r2_cache,
    )
    thread_id = f"eval-{int(time.time())}"
    config = {"configurable": {"thread_id": thread_id}}

    # 先跑全自动两轮（获取未人工裁定前的预测结果）
    auto_out = graph.invoke(
        {
            "topic": "大模型赋能电力负荷预测",
            "papers": papers,
            "enable_round2": True,
            "enable_hitl": False,
            "max_workers": max_workers,
        },
        config={"configurable": {"thread_id": f"{thread_id}-auto"}},
    )
    auto_preds = auto_out["final_results"]
    auto_stats = auto_out["stats"]
    auto_metrics = compute_a_metrics(papers, auto_preds, treat_b_as_a=False)

    # 再跑开启 HITL 的完整闭环：遇到 B 类自动 interrupt，人工用真实标注裁定 B 类后 resume
    hitl_out = graph.invoke(
        {
            "topic": "大模型赋能电力负荷预测",
            "papers": papers,
            "enable_round2": True,
            "enable_hitl": True,
            "max_workers": max_workers,
        },
        config=config,
    )
    if hitl_out.get("__interrupt__"):
        pending = hitl_out["__interrupt__"][0].value["pending_review"]
        gold_by_id = {p["paper_id"]: p["gold"] for p in papers}
        overrides = {item["paper_id"]: gold_by_id[item["paper_id"]] for item in pending}
        hitl_out = resume_screening_review(graph, thread_id=thread_id, overrides=overrides)

    hitl_preds = hitl_out["final_results"]
    hitl_stats = hitl_out["stats"]
    hitl_metrics = compute_a_metrics(papers, hitl_preds, treat_b_as_a=False)

    elapsed = time.perf_counter() - t0

    n_a = sum(1 for p in papers if p["gold"] == "A")
    n_c = sum(1 for p in papers if p["gold"] == "C")
    n_d = sum(1 for p in papers if p["gold"] == "D")
    n_hard = sum(1 for p in papers if p["gold_pre"] == "B")

    def _format_cases(cases: list[dict], limit: int = 8) -> str:
        if not cases:
            return "- 无"
        lines = []
        for c in cases[:limit]:
            lines.append(
                f"- `[#{c['paper_id']}]` 真实=`{c['gold']}`（初筛曾为 `{c['gold_pre']}`）| 预测=`{c['pred']}`\n"
                f"  - 标题：{c['title']}\n"
                f"  - 理由：{c['reason']}"
            )
        return "\n".join(lines)

    report = f"""# Step 2：A/B/C/D 文献筛选 Agent 离线对比评测报告

- 模型：`{model_name}`
- 评测样本：{len(papers)} 篇真实去重文献（来自 `dedup_747.csv` 金标准：A 类 {n_a} / C 类 {n_c} / D 类 {n_d}，含原 B 类难边界样本 {n_hard} 篇）
- 总耗时：{elapsed:.1f} 秒

## 1. 核心指标对比（A 类核心文献识别）

| 方案 | A 类 Precision | A 类 Recall | A 类 F1 | 三分类准确率 | 误纳 (FP) | 漏检 (FN) | 人工复核量 | 人工省力率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline（单轮朴素 Prompt） | {baseline_metrics['precision']:.2%} | {baseline_metrics['recall']:.2%} | {baseline_metrics['f1']:.2%} | {baseline_metrics['exact_3class_acc']:.2%} | {baseline_metrics['fp']} | {baseline_metrics['fn']} | 0 篇 | — |
| Two-Round Agent（全自动，不看 B 类） | {auto_metrics['precision']:.2%} | {auto_metrics['recall']:.2%} | {auto_metrics['f1']:.2%} | {auto_metrics['exact_3class_acc']:.2%} | {auto_metrics['fp']} | {auto_metrics['fn']} | 0 篇 | 100.0% |
| **Two-Round Agent + HITL（仅人工核 B 类）** | **{hitl_metrics['precision']:.2%}** | **{hitl_metrics['recall']:.2%}** | **{hitl_metrics['f1']:.2%}** | **{hitl_metrics['exact_3class_acc']:.2%}** | **{hitl_metrics['fp']}** | **{hitl_metrics['fn']}** | **{hitl_stats['b_boundary_count']} 篇** | **{hitl_stats['human_effort_saved_ratio']:.1%}** |

> 过程统计：二轮共对 `{auto_stats['round2_verified_count']}` 篇高价值/低置信度候选做了二次三问核查，最终仅将 `{hitl_stats['b_boundary_count']}` 篇边界模糊的 B 类样本交给人工确认，省去了 **{hitl_stats['human_effort_saved_ratio']:.1%}** 的人工逐篇筛查工作量。

## 2. Baseline 典型 Bad Cases（前 5 例）

### Baseline 误纳（把 C/D 当成 A）
{_format_cases(baseline_metrics['false_positives'], limit=5)}

### Baseline 漏检（漏掉真实 A 类）
{_format_cases(baseline_metrics['false_negatives'], limit=5)}

## 3. 优化版（Two-Round + HITL）残余 Bad Cases

### 误纳（FP = {hitl_metrics['fp']}）
{_format_cases(hitl_metrics['false_positives'], limit=8)}

### 漏检（FN = {hitl_metrics['fn']}）
{_format_cases(hitl_metrics['false_negatives'], limit=8)}
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return {
        "baseline": baseline_metrics,
        "auto": auto_metrics,
        "hitl": hitl_metrics,
        "hitl_stats": hitl_stats,
        "report_path": str(report_path),
        "report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ScholarAgent A/B/C/D 筛选离线对比评测")
    parser.add_argument("--sample", type=int, default=60, help="分层抽样篇数（默认 60）")
    parser.add_argument("--all", action="store_true", help="跑全量 747 篇")
    parser.add_argument("--workers", type=int, default=6, help="并发线程数（默认 6）")
    parser.add_argument("--seed", type=int, default=42, help="抽样随机种子")
    args = parser.parse_args()

    gold_path = PROJECT_ROOT / "data" / "raw" / "dedup_747.csv"
    cache_dir = PROJECT_ROOT / "data" / "processed"
    report_path = cache_dir / "screening_eval_report.md"

    all_papers = load_gold_747(gold_path)
    papers = all_papers if args.all else stratified_sample(all_papers, args.sample, seed=args.seed)

    llm = OpenAICompatibleLLM()
    result = evaluate_screening(
        papers,
        llm,
        cache_dir=cache_dir,
        report_path=report_path,
        max_workers=args.workers,
        model_name=llm.model,
    )
    print(result["report"])


if __name__ == "__main__":
    main()
