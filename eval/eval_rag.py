"""核心文献 RAG 检索与防幻觉问答离线评测脚本。

评测两层指标（全部基于比赛核定的 97 篇核心 A 类文献 + 20 道真实学术问答集）：
1. 检索层消融对比（18 道库内题，含 8 道「中文问英文论文」跨语种难题）：
   - Baseline：纯 BM25 稀疏检索（无双语扩词、无向量融合）
   - Vector Only：纯本地 TF-IDF 语义向量余弦检索
   - Hybrid + RRF（完整方案）：中英双语查询改写 + BM25 + 向量双路召回 + RRF 重排
   指标：Hit@1、Hit@3、Hit@5、MRR@5，并单独拆出「跨语种中文问英文论文」Hit@5！
2. 端到端生成与防幻觉层（DeepSeek + 后置引用校验器，20 道全量含 2 道库外拒答题）：
   - 引用合法率（回答中 `[#ID]` 无编造假文献的比例）
   - 库内关键事实命中率（核对答案是否准确命中真实数据/方法名）
   - 库外拒答准确率（面对火星核聚变/加密货币等无关题，是否正确拒答不胡编）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scholar_agent.llm import OpenAICompatibleLLM, StructuredLLM  # noqa: E402
from scholar_agent.rag import HybridLiteratureRAG, load_core_papers  # noqa: E402


def evaluate_retrieval(
    rag: HybridLiteratureRAG,
    dataset: list[dict],
    *,
    mode: str,
    use_bilingual_expansion: bool,
    top_k: int = 5,
) -> dict:
    in_corpus = [item for item in dataset if not item.get("expected_refusal")]
    hit1 = hit3 = hit5 = 0
    zh_en_total = zh_en_hit5 = 0
    mrr_sum = 0.0
    missed: list[dict] = []

    for item in in_corpus:
        gold_ids = set(item["gold_paper_ids"])
        _, hits = rag.search(
            item["question"],
            top_k=top_k,
            mode=mode,  # type: ignore[arg-type]
            use_bilingual_expansion=use_bilingual_expansion,
        )
        retrieved_ids = [h.paper_id for h in hits]
        rank = next((i + 1 for i, pid in enumerate(retrieved_ids) if pid in gold_ids), None)

        if item["category"] == "zh_to_en":
            zh_en_total += 1
            if rank is not None and rank <= 5:
                zh_en_hit5 += 1

        if rank is not None:
            if rank <= 1:
                hit1 += 1
            if rank <= 3:
                hit3 += 1
            if rank <= 5:
                hit5 += 1
                mrr_sum += 1.0 / rank
        else:
            missed.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "question": item["question"],
                    "gold": list(gold_ids),
                    "got": retrieved_ids,
                }
            )

    n = len(in_corpus)
    return {
        "total": n,
        "hit1": hit1 / n if n else 0.0,
        "hit3": hit3 / n if n else 0.0,
        "hit5": hit5 / n if n else 0.0,
        "mrr5": mrr_sum / n if n else 0.0,
        "zh_to_en_hit5": zh_en_hit5 / zh_en_total if zh_en_total else 0.0,
        "zh_to_en_counts": f"{zh_en_hit5}/{zh_en_total}",
        "missed": missed,
    }


def evaluate_generation(
    rag: HybridLiteratureRAG,
    dataset: list[dict],
    llm: StructuredLLM,
    *,
    max_workers: int = 5,
) -> dict:
    results: list[dict] = []

    def _run_one(item: dict) -> dict:
        ans = rag.answer_question(item["question"], llm=llm, top_k=5, mode="hybrid")
        gold_ids = set(item["gold_paper_ids"])
        expected_refusal = bool(item.get("expected_refusal"))

        if expected_refusal:
            correct_behavior = ans.verification.is_refusal and len(ans.verification.cited_ids) == 0
            fact_hit = True
            gold_cited = True
        else:
            lowered_ans = ans.answer.lower()
            expected_facts = item.get("expected_facts", [])
            fact_hit = (
                any(f.lower() in lowered_ans for f in expected_facts)
                if expected_facts
                else True
            )
            gold_cited = bool(gold_ids.intersection(set(ans.verification.valid_ids)))
            correct_behavior = ans.verification.passed and fact_hit and gold_cited

        return {
            "id": item["id"],
            "category": item["category"],
            "question": item["question"],
            "expected_refusal": expected_refusal,
            "answer": ans.answer,
            "cited_ids": ans.verification.cited_ids,
            "invalid_ids": ans.verification.invalid_ids,
            "citation_passed": ans.verification.passed,
            "is_refusal": ans.verification.is_refusal,
            "gold_cited": gold_cited,
            "fact_hit": fact_hit,
            "correct": correct_behavior,
        }

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = {pool.submit(_run_one, item): item for item in dataset}
        for fut in as_completed(futures):
            results.append(fut.result())

    results.sort(key=lambda r: r["id"])
    in_corpus = [r for r in results if not r["expected_refusal"]]
    out_corpus = [r for r in results if r["expected_refusal"]]

    zero_hallucinated_ids = sum(1 for r in results if len(r["invalid_ids"]) == 0)
    gold_cited_count = sum(1 for r in in_corpus if r["gold_cited"])
    fact_hit_count = sum(1 for r in in_corpus if r["fact_hit"])
    refusal_ok_count = sum(1 for r in out_corpus if r["is_refusal"])

    return {
        "total": len(results),
        "zero_fabricated_id_rate": zero_hallucinated_ids / len(results) if results else 0.0,
        "gold_citation_hit_rate": gold_cited_count / len(in_corpus) if in_corpus else 0.0,
        "fact_hit_rate": fact_hit_count / len(in_corpus) if in_corpus else 0.0,
        "out_of_corpus_refusal_rate": refusal_ok_count / len(out_corpus) if out_corpus else 0.0,
        "counts": {
            "zero_fabricated": f"{zero_hallucinated_ids}/{len(results)}",
            "gold_cited": f"{gold_cited_count}/{len(in_corpus)}",
            "fact_hit": f"{fact_hit_count}/{len(in_corpus)}",
            "refusal_ok": f"{refusal_ok_count}/{len(out_corpus)}",
        },
        "details": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ScholarAgent 核心文献 RAG 离线评测")
    parser.add_argument("--retrieval-only", action="store_true", help="仅跑检索层消融评测（0 API 成本）")
    parser.add_argument("--workers", type=int, default=5, help="生成评测并发数")
    args = parser.parse_args()

    gold_csv = PROJECT_ROOT / "data" / "raw" / "dedup_747.csv"
    dataset_path = PROJECT_ROOT / "eval" / "rag_eval_dataset.json"
    report_path = PROJECT_ROOT / "data" / "processed" / "rag_eval_report.md"

    papers = load_core_papers(gold_csv, only_a=True)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    rag = HybridLiteratureRAG(papers)

    t0 = time.perf_counter()
    m_bm25 = evaluate_retrieval(rag, dataset, mode="bm25", use_bilingual_expansion=False)
    m_vec = evaluate_retrieval(rag, dataset, mode="vector", use_bilingual_expansion=False)
    m_hybrid = evaluate_retrieval(rag, dataset, mode="hybrid", use_bilingual_expansion=True)

    gen_section = ""
    model_name = "retrieval-only"
    if not args.retrieval_only:
        llm = OpenAICompatibleLLM()
        model_name = llm.model
        gen = evaluate_generation(rag, dataset, llm, max_workers=args.workers)
        sample_qa = "\n\n".join(
            f"- **{r['id']}**（{r['category']}）问：{r['question']}\n"
            f"  - 引用：`{r['cited_ids']}` | 非法编造 ID：`{r['invalid_ids']}` | 命中正确论文：`{r['gold_cited']}` | 拒答：`{r['is_refusal']}`\n"
            f"  - 回答摘要：{r['answer'][:160].replace(chr(10), ' ')}…"
            for r in gen["details"][:5] + gen["details"][-2:]
        )
        gen_section = f"""
## 2. 端到端生成与防幻觉引用评测（模型：`{model_name}`，20 题）

| 评测指标 | 实测结果 | 明细 |
| --- | ---: | --- |
| 引用合法率（零编造假文献 ID） | **{gen['zero_fabricated_id_rate']:.1%}** | {gen['counts']['zero_fabricated']} |
| 正确核心文献引用命中率 | **{gen['gold_citation_hit_rate']:.1%}** | {gen['counts']['gold_cited']} |
| 关键实验/方法事实命中率 | **{gen['fact_hit_rate']:.1%}** | {gen['counts']['fact_hit']} |
| 库外无关题正确拒答率（防幻觉） | **{gen['out_of_corpus_refusal_rate']:.1%}** | {gen['counts']['refusal_ok']} |

### 典型问答与防幻觉样例
{sample_qa}
"""

    elapsed = time.perf_counter() - t0
    bm25_miss_lines = (
        "\n".join(f"- `{m['id']}`（{m['category']}）：{m['question']}（期望 {m['gold']}，召回 {m['got']}）" for m in m_bm25["missed"])
        or "- 无"
    )
    hybrid_miss_lines = (
        "\n".join(f"- `{m['id']}`（{m['category']}）：{m['question']}（期望 {m['gold']}，召回 {m['got']}）" for m in m_hybrid["missed"])
        or "- 无"
    )

    report = f"""# Step 3：核心文献混合检索 RAG 与防幻觉引用离线评测报告

- 知识库规模：{len(papers)} 篇核心 A 类文献（切分为 {len(rag.chunks)} 个检索片段，中英双语）
- 评测集：`eval/rag_eval_dataset.json`（20 题：8 题中文问英文论文 + 6 题中文问中文论文 + 4 题英文精确查询 + 2 题库外防幻觉拒答题）
- 总耗时：{elapsed:.1f} 秒

## 1. 检索层消融对比（18 道库内学术问答题）

| 检索方案 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | 跨语种（中文问英文）Hit@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline：纯 BM25 稀疏检索 | {m_bm25['hit1']:.1%} | {m_bm25['hit3']:.1%} | {m_bm25['hit5']:.1%} | {m_bm25['mrr5']:.3f} | {m_bm25['zh_to_en_hit5']:.1%} ({m_bm25['zh_to_en_counts']}) |
| 纯语义向量检索（TF-IDF + 3-gram） | {m_vec['hit1']:.1%} | {m_vec['hit3']:.1%} | {m_vec['hit5']:.1%} | {m_vec['mrr5']:.3f} | {m_vec['zh_to_en_hit5']:.1%} ({m_vec['zh_to_en_counts']}) |
| **Hybrid（双语改写 + BM25 + 向量 + RRF 重排）** | **{m_hybrid['hit1']:.1%}** | **{m_hybrid['hit3']:.1%}** | **{m_hybrid['hit5']:.1%}** | **{m_hybrid['mrr5']:.3f}** | **{m_hybrid['zh_to_en_hit5']:.1%} ({m_hybrid['zh_to_en_counts']})** |

### Baseline（纯 BM25）漏召回样本
{bm25_miss_lines}

### Hybrid + RRF 漏召回样本
{hybrid_miss_lines}
{gen_section}
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
