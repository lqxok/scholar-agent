"""A/B/C/D 两轮分层筛选与人工复核（HITL）Agent（基于 LangGraph 状态机 + SqliteSaver）。

直接工程化复现「超星杯」省赛的核心筛选方法论：
1. round1_screen_node：按四级判定标准（A 高度相关 / B 待核边界 / C 外围相关 / D 明显无关）批量初筛，
   强制模型输出「研究对象」与「大模型实际作用」两个锚点字段；
2. round2_verify_node：仅对初筛为 A / B 或低置信度 C 的边界样本做二轮严格复核，
   用精细边界清单剔除「传统深度学习冒充大模型」「通用时序未做电力负荷」「仅引言提及 LLM」的伪装者；
3. human_review_node（Human-in-the-Loop）：二轮后仍为 B 类（存疑）的样本通过 LangGraph 原生
   interrupt() 暂停并持久化状态，交由人工裁定后通过 Command(resume=...) 恢复；
4. finalize_node：汇总最终 A / C / D 结果与人工工作量节省率。
"""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field

from .llm import StructuredLLM


class ScreeningDecision(BaseModel):
    """单篇论文的严格结构化筛选判定。"""

    model_config = ConfigDict(extra="forbid")

    label: Literal["A", "B", "C", "D"] = Field(
        description="A=高度相关核心文献；B=边界模糊待人工复核；C=外围相关不纳入；D=明显无关直接排除"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="判定置信度 0~1")
    target_object: str = Field(min_length=1, description="论文真实研究对象（如居民电力负荷/风电出力/韧带载荷）")
    model_role: str = Field(min_length=1, description="大模型或时序基础模型在文中的实际作用")
    reason: str = Field(min_length=2, description="简明判定依据（1~2 句话）")


class BaselineDecision(BaseModel):
    """Baseline 单轮朴素筛选输出（仅用于消融对比评测）。"""

    model_config = ConfigDict(extra="forbid")

    label: Literal["A", "C", "D"]
    reason: str = Field(min_length=1)


class ScreeningAgentState(TypedDict, total=False):
    topic: str
    papers: list[dict]
    enable_round2: bool
    enable_hitl: bool
    max_workers: int
    round1_results: dict[str, dict]
    round2_results: dict[str, dict]
    pending_human_review: list[dict]
    human_overrides: dict[str, str]
    final_results: dict[str, dict]
    stats: dict


BASELINE_SYSTEM_PROMPT = """你是一名科研文献筛选助手。请根据论文的标题和摘要，判断它是否属于「大模型赋能电力负荷预测」的核心文献。
分类标准：
- A：相关核心文献
- C：外围相关但不纳入
- D：明显无关
请直接输出 JSON。"""

ROUND1_SYSTEM_PROMPT = """你是严谨的科研文献信息检索筛选专家，正在对候选文献执行第一轮 A/B/C/D 四级分类筛选。
研究主题：大模型赋能电力负荷预测（Electricity Load Forecasting with LLMs / Pre-trained Language Models / Time Series Foundation Models）。

【严格四级判定标准】
- A（高度相关）：同时满足两个条件——
  (1) 预测对象明确为「电力负荷 / 用电负荷 / 电网负荷 / 建筑或园区电负荷 / 居民电负荷 / 电动汽车充电负荷 / 配变负荷 / 电力需求（含综合能源系统中明确包含电负荷预测）」；
  (2) 大语言模型（LLM、GPT、DeepSeek、Qwen、LLaMA 等）、预训练语言模型（PLM、BERT/GPT-2 迁移用于负荷预测）或时间序列基础模型（TSFM、Chronos、TimesFM、TimeGPT、Moirai、Time-MoE、Timer 等）**实际参与负荷预测建模、微调适配、提示工程或基准评测**；或者是专门针对「大模型+电力负荷预测」的系统性综述。
- B（待核相关/边界存疑）：同时涉及电力负荷预测和大模型/基础模型，但摘要信息不足以判断大模型是否真正参与核心预测建模、或电负荷是否为核心对象（例如同时含风光荷但电负荷地位不明确、或摘要为空仅凭标题高度疑似），需要二次核查或人工确认。
- C（外围相关，不纳入）：与主题沾边但不满足核心纳入条件，典型包括：
  (1) 传统深度学习/机器学习电力负荷预测（LSTM、CNN、Transformer、TCN、GNN、随机森林等），没有使用 LLM/PLM/TSFM；
  (2) 通用时间序列大模型/基础模型（如在 ETT/Weather 等通用基准测试），但并非面向电力负荷预测场景；
  (3) 大模型用于电力系统其他任务（如电网调度问答、设备故障诊断、客服、新能源风电/光伏发电功率预测），而非电力负荷预测；
  (4) 仅在展望或引言中顺带提及大模型潜在应用，正文方法并未实际使用。
- D（明显无关，直接排除）：非电力领域（如机械结构载荷、医学韧带载荷、认知负荷、服务器/算力计算负载、交通流量等 `load` 歧义噪声），或完全不涉及预测任务。

【输出要求】
先如实填写 `target_object`（真实研究对象）和 `model_role`（大模型实际作用），再给出 `label`（A/B/C/D）、`confidence`（0~1）和简明 `reason`。宁可在拿不准时标 B，也不要把模糊样本草率判死。"""

ROUND2_SYSTEM_PROMPT = """你是科研文献二轮复核专家，专门复查第一轮被标为 A 类、B 类或低置信度的候选论文，目标是在**不漏掉真正核心文献（高 Recall）**的前提下，**剔除伪装者（高 Precision）**。

请逐项执行「三问核查」：
1. **对象核查**：论文核心预测目标是否确实包含「电力/用电/电网/建筑/居民/EV充电负荷」？如果只是风电/光伏出力预测、通用 ETT 数据集、电价预测、电网故障诊断，必须改判为 C！如果是机械/医疗/算力负载，必须改判为 D！
2. **模型核查**：文中是否真实使用了 **LLM / 预训练语言模型（GPT-2/BERT/LLaMA/DeepSeek/Qwen 等）/ 时序基础模型（Chronos/TimesFM/TimeGPT/Time-MoE/Moirai 等）** 参与负荷预测或系统综述？如果只是普通 Transformer / PatchTST / Informer / LSTM / BiLSTM（从头训练的传统深度模型，哪怕叫「大模型」或「大尺度模型」但本质不是预训练语言/时序基础模型），必须改判为 C！
   注意：若论文用 BERT/GPT-2 等预训练语言模型做负荷预测或外部文本融合预测，属于有效 A 类；若论文把 Chronos/TimesFM/TimeGPT/Time-MoE 评测或微调在电力负荷上，属于明确 A 类！
3. **归类收敛**：
   - 满足上述两项且证据明确 → 判 **A**；
   - 明确不满足某一项 → 判 **C** 或 **D**；
   - 只有在摘要缺失或语义依然存在真实歧义、必须查全文才能定夺时，才保留为 **B**（转人工复核）。"""


def _format_paper_prompt(paper: dict) -> str:
    title = paper.get("title") or "（无标题）"
    year = paper.get("year") or "未知"
    venue = paper.get("venue") or paper.get("sources") or "未知"
    abstract = (paper.get("abstract") or "").strip()
    if len(abstract) > 1800:
        abstract = abstract[:1800] + "…"
    if not abstract:
        abstract = "（摘要缺失，请谨慎结合标题判断；若高度疑似但缺少方法细节请标 B）"
    return f"标题：{title}\n年份：{year}\n来源/刊物：{venue}\n摘要：{abstract}"


def screen_single_baseline(paper: dict, llm: StructuredLLM) -> dict:
    """运行单轮朴素 Baseline 筛选。"""
    decision = llm.complete_json(
        BASELINE_SYSTEM_PROMPT,
        _format_paper_prompt(paper),
        BaselineDecision,
        temperature=0.0,
    )
    return {
        "paper_id": str(paper["paper_id"]),
        "label": decision.label,
        "confidence": 1.0,
        "reason": decision.reason,
    }


def _load_cache(cache_path: Path | None) -> dict[str, dict]:
    if not cache_path or not cache_path.exists():
        return {}
    cached: dict[str, dict] = {}
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            cached[str(item["paper_id"])] = item
    return cached


def _append_cache(cache_path: Path | None, record: dict) -> None:
    if not cache_path:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_screening_agent_graph(
    llm: StructuredLLM,
    *,
    checkpoint_path: str | Path | None = None,
    round1_cache_path: Path | None = None,
    round2_cache_path: Path | None = None,
):
    """构建 A/B/C/D 两轮分层筛选 + HITL 人工复核 LangGraph 状态机。"""
    if checkpoint_path is None:
        conn = sqlite3.connect(":memory:", check_same_thread=False)
    else:
        cp = Path(checkpoint_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(cp, check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()

    def round1_screen_node(state: ScreeningAgentState) -> dict:
        papers = state["papers"]
        max_workers = max(1, int(state.get("max_workers", 4)))
        cached = _load_cache(round1_cache_path)
        results: dict[str, dict] = {}
        todo: list[dict] = []

        for p in papers:
            pid = str(p["paper_id"])
            if pid in cached:
                results[pid] = cached[pid]
            else:
                todo.append(p)

        def _worker(paper: dict) -> dict:
            decision = llm.complete_json(
                ROUND1_SYSTEM_PROMPT,
                _format_paper_prompt(paper),
                ScreeningDecision,
                temperature=0.0,
            )
            return {"paper_id": str(paper["paper_id"]), **decision.model_dump()}

        if todo:
            if max_workers == 1:
                for p in todo:
                    rec = _worker(p)
                    results[rec["paper_id"]] = rec
                    _append_cache(round1_cache_path, rec)
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures = {pool.submit(_worker, p): p for p in todo}
                    for fut in as_completed(futures):
                        rec = fut.result()
                        results[rec["paper_id"]] = rec
                        _append_cache(round1_cache_path, rec)

        return {"round1_results": results}

    def round2_verify_node(state: ScreeningAgentState) -> dict:
        r1 = state.get("round1_results", {})
        if not state.get("enable_round2", True):
            return {"round2_results": {}}

        papers_by_id = {str(p["paper_id"]): p for p in state["papers"]}
        max_workers = max(1, int(state.get("max_workers", 4)))
        cached = _load_cache(round2_cache_path)
        results: dict[str, dict] = {}
        todo: list[tuple[dict, dict]] = []

        # 仅复核 A / B 以及低置信度 C（< 0.80），把高置信度 C/D 直接放过以省成本提速
        for pid, dec in r1.items():
            needs_verify = (
                dec["label"] in ("A", "B")
                or (dec["label"] == "C" and float(dec.get("confidence", 1.0)) < 0.80)
            )
            if not needs_verify:
                continue
            if pid in cached:
                results[pid] = cached[pid]
            else:
                todo.append((papers_by_id[pid], dec))

        def _worker(paper: dict, r1_dec: dict) -> dict:
            user_prompt = (
                f"{_format_paper_prompt(paper)}\n\n"
                f"【第一轮初筛结果】\n"
                f"初判分类：{r1_dec['label']}（置信度 {r1_dec['confidence']}）\n"
                f"初判研究对象：{r1_dec['target_object']}\n"
                f"初判模型作用：{r1_dec['model_role']}\n"
                f"初判理由：{r1_dec['reason']}\n\n"
                "请按二轮「三问核查」标准重新审定，并输出最终 JSON。"
            )
            decision = llm.complete_json(
                ROUND2_SYSTEM_PROMPT,
                user_prompt,
                ScreeningDecision,
                temperature=0.0,
            )
            return {"paper_id": str(paper["paper_id"]), **decision.model_dump()}

        if todo:
            if max_workers == 1:
                for p, r1_dec in todo:
                    rec = _worker(p, r1_dec)
                    results[rec["paper_id"]] = rec
                    _append_cache(round2_cache_path, rec)
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures = {pool.submit(_worker, p, r1_dec): p for p, r1_dec in todo}
                    for fut in as_completed(futures):
                        rec = fut.result()
                        results[rec["paper_id"]] = rec
                        _append_cache(round2_cache_path, rec)

        return {"round2_results": results}

    def _merged_decisions(state: ScreeningAgentState) -> dict[str, dict]:
        merged = dict(state.get("round1_results", {}))
        merged.update(state.get("round2_results", {}))
        return merged

    def route_after_round2(state: ScreeningAgentState) -> str:
        if not state.get("enable_hitl", True):
            return "finalize_node"
        merged = _merged_decisions(state)
        has_b = any(d["label"] == "B" for d in merged.values())
        return "human_review_node" if has_b else "finalize_node"

    def human_review_node(state: ScreeningAgentState) -> dict:
        merged = _merged_decisions(state)
        papers_by_id = {str(p["paper_id"]): p for p in state["papers"]}
        pending = [
            {
                "paper_id": pid,
                "title": papers_by_id[pid].get("title", ""),
                "year": papers_by_id[pid].get("year", ""),
                "abstract": (papers_by_id[pid].get("abstract") or "")[:400],
                "ai_reason": dec.get("reason", ""),
                "target_object": dec.get("target_object", ""),
                "model_role": dec.get("model_role", ""),
            }
            for pid, dec in merged.items()
            if dec["label"] == "B"
        ]
        # 原生 LangGraph interrupt：暂停图执行并持久化，待人工裁定 B 类边界样本后恢复
        review_payload = interrupt({"pending_review": pending})
        overrides = {}
        if isinstance(review_payload, dict):
            raw_overrides = review_payload.get("overrides", {})
            if isinstance(raw_overrides, dict):
                overrides = {
                    str(k): str(v).upper()
                    for k, v in raw_overrides.items()
                    if str(v).upper() in ("A", "C", "D")
                }
        return {
            "pending_human_review": pending,
            "human_overrides": overrides,
        }

    def finalize_node(state: ScreeningAgentState) -> dict:
        merged = _merged_decisions(state)
        overrides = state.get("human_overrides", {})
        final_results: dict[str, dict] = {}
        counts = {"A": 0, "B": 0, "C": 0, "D": 0}
        b_sent_to_human = 0

        for pid, dec in merged.items():
            rec = dict(dec)
            if dec["label"] == "B":
                b_sent_to_human += 1
            if pid in overrides:
                rec["label"] = overrides[pid]
                rec["human_reviewed"] = True
            else:
                rec["human_reviewed"] = False
            counts[rec["label"]] = counts.get(rec["label"], 0) + 1
            final_results[pid] = rec

        total = len(final_results)
        human_effort_saved = 1.0 - (b_sent_to_human / total) if total else 1.0
        return {
            "final_results": final_results,
            "stats": {
                "total": total,
                "round2_verified_count": len(state.get("round2_results", {})),
                "b_boundary_count": b_sent_to_human,
                "human_reviewed_count": len(overrides),
                "human_effort_saved_ratio": round(human_effort_saved, 4),
                "label_counts": counts,
            },
        }

    builder = StateGraph(ScreeningAgentState)
    builder.add_node("round1_screen_node", round1_screen_node)
    builder.add_node("round2_verify_node", round2_verify_node)
    builder.add_node("human_review_node", human_review_node)
    builder.add_node("finalize_node", finalize_node)
    builder.add_edge(START, "round1_screen_node")
    builder.add_edge("round1_screen_node", "round2_verify_node")
    builder.add_conditional_edges(
        "round2_verify_node",
        route_after_round2,
        {"human_review_node": "human_review_node", "finalize_node": "finalize_node"},
    )
    builder.add_edge("human_review_node", "finalize_node")
    builder.add_edge("finalize_node", END)
    return builder.compile(checkpointer=saver)


def resume_screening_review(graph, thread_id: str, overrides: dict[str, str]) -> dict:
    """人工完成 B 类边界裁定后，恢复被 interrupt 挂起的筛选状态机。"""
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(Command(resume={"overrides": overrides}), config=config)
