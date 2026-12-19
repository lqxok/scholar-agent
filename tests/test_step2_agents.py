"""Step 2 单元测试（离线 Mock，零网络零 API 成本，完整验证 LangGraph 状态机流转）。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "eval"))

from scholar_agent.academic_apis import SearchBatchResult  # noqa: E402
from scholar_agent.llm import OpenAICompatibleLLM  # noqa: E402
from scholar_agent.models import RawPaper  # noqa: E402
from scholar_agent.screening_agent import (  # noqa: E402
    ScreeningDecision,
    build_screening_agent_graph,
    resume_screening_review,
)
from scholar_agent.search_agent import (  # noqa: E402
    ConceptGroup,
    SearchPlanOutput,
    SearchRefinementOutput,
    run_search_agent,
)
from eval_screening import compute_a_metrics  # noqa: E402

T = TypeVar("T", bound=BaseModel)


class FakeSearchProvider:
    """模拟比赛真实的三轮检索 S1(428 含噪声) -> S2(27 过严) -> S3(125 平衡)。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def search(self, query: str, max_per_source: int = 15) -> SearchBatchResult:
        self.calls.append(query)
        idx = len(self.calls)
        if idx == 1:
            return SearchBatchResult(
                query=query,
                total_hits=428,
                source_hits={"arXiv": 120, "OpenAlex": 308},
                papers=[
                    RawPaper(0, "OpenAlex", "Benchmarking Time Series Foundation Models for Household Electricity Load Forecasting"),
                    RawPaper(1, "OpenAlex", "Data-driven computing ligament loading mechanisms with deep learning"),
                    RawPaper(2, "OpenAlex", "Beam-on-elastic-foundation mechanical load analysis"),
                ],
            )
        if idx == 2:
            return SearchBatchResult(
                query=query,
                total_hits=27,
                source_hits={"arXiv": 8, "OpenAlex": 19},
                papers=[
                    RawPaper(0, "OpenAlex", "Benchmarking Time Series Foundation Models for Household Electricity Load Forecasting"),
                ],
            )
        return SearchBatchResult(
            query=query,
            total_hits=125,
            source_hits={"arXiv": 35, "OpenAlex": 90},
            papers=[
                RawPaper(0, "OpenAlex", "Benchmarking Time Series Foundation Models for Household Electricity Load Forecasting"),
                RawPaper(1, "OpenAlex", "Parameter-Efficient Fine-Tuning of Time-Series Foundation Models for EV Charging Load Forecasting"),
            ],
        )


class ScriptedLLM:
    """按调用顺序返回预设结构化响应的测试模型。"""

    def __init__(self, responses: list[BaseModel]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        *,
        temperature: float = 0.0,
        max_retries: int = 2,
    ) -> T:
        self.prompts.append(user_prompt)
        item = self._responses.pop(0)
        return response_model.model_validate(item.model_dump())

    def complete_text(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2) -> str:
        return "ok"


class Step2AgentTests(unittest.TestCase):
    def test_search_agent_refines_s1_to_s3_and_tracks_set_diff(self) -> None:
        llm = ScriptedLLM(
            [
                SearchPlanOutput(
                    concept_groups=[
                        ConceptGroup(name="A-大模型", zh_terms=["大语言模型", "时序基础模型"], en_terms=["LLM", "TSFM"]),
                        ConceptGroup(name="B-电力负荷", zh_terms=["电力负荷", "负荷"], en_terms=["electric load", "load"]),
                        ConceptGroup(name="C-预测", zh_terms=["预测"], en_terms=["forecast", "predict"]),
                    ],
                    api_query='("LLM" OR "TSFM") AND ("electric load" OR load) AND (forecast OR predict)',
                    wos_query='TS=("large language model*" OR TSFM) AND TS=("electric load*" OR load)',
                    cnki_query='主题=("大模型" AND "负荷" AND "预测")',
                    rationale="首轮宽泛覆盖，注意 load 可能混入机械载荷噪声。",
                ),
                SearchRefinementOutput(
                    diagnosis="too_noisy",
                    should_refine=True,
                    noise_examples=["Data-driven computing ligament loading mechanisms with deep learning"],
                    refined_api_query='("LLM" OR "TSFM") AND ("electric load" OR "electricity load") AND (forecast OR predict)',
                    reason="命中 428 篇且混入韧带载荷、机械载荷噪声，移除独立词 load。",
                ),
                SearchRefinementOutput(
                    diagnosis="too_narrow",
                    should_refine=True,
                    noise_examples=[],
                    refined_api_query='("LLM" OR "TSFM") AND ("electric load" OR "load forecasting" OR "charging load")',
                    reason="仅剩 27 篇存在漏检风险，补充 load forecasting 与 charging load 精确短语。",
                ),
                SearchRefinementOutput(
                    diagnosis="balanced",
                    should_refine=False,
                    noise_examples=[],
                    refined_api_query='("LLM" OR "TSFM") AND ("electric load" OR "load forecasting" OR "charging load")',
                    reason="命中 125 篇，噪声剔除且覆盖 EV 充电负荷等具体场景，达到平衡。",
                ),
            ]
        )
        provider = FakeSearchProvider()
        result = run_search_agent("大模型赋能电力负荷预测", llm=llm, provider=provider, max_rounds=3)

        self.assertEqual(len(result["rounds"]), 3)
        self.assertEqual([r["round"] for r in result["rounds"]], ["S1", "S2", "S3"])
        self.assertEqual(result["rounds"][0]["diagnosis"], "too_noisy")
        self.assertEqual(result["rounds"][1]["diagnosis"], "too_narrow")
        self.assertEqual(result["rounds"][2]["diagnosis"], "balanced")
        # S2 相比 S1 剔除了 2 条噪声，S3 相比 S2 新增了 1 条 EV 充电负荷文献
        self.assertEqual(result["rounds"][1]["diff_vs_prev"]["removed_count"], 2)
        self.assertEqual(result["rounds"][2]["diff_vs_prev"]["added_count"], 1)
        self.assertEqual(len(result["collected_papers"]), 2)

    def test_screening_agent_two_rounds_and_hitl_interrupt_resume(self) -> None:
        papers = [
            {"paper_id": "1", "title": "Time-MoE for EV Charging Load Forecasting", "abstract": "Uses Time-MoE LoRA for EV load."},
            {"paper_id": "2", "title": "LLM for Multi-Energy Grid Analysis", "abstract": "Mentions load and solar, details unclear."},
            {"paper_id": "3", "title": "Ligament Loading Mechanisms", "abstract": "Biomechanics study of human ligament."},
        ]
        # Round 1: paper 1 -> A, paper 2 -> B, paper 3 -> D (high conf, skipped in Round 2!)
        # Round 2: verifies only paper 1 (kept A) and paper 2 (still B -> triggers HITL interrupt!)
        llm = ScriptedLLM(
            [
                ScreeningDecision(label="A", confidence=0.95, target_object="EV 充电负荷", model_role="Time-MoE 微调预测", reason="明确符合 A 类"),
                ScreeningDecision(label="B", confidence=0.60, target_object="综合能源", model_role="不明确", reason="需核实是否核心预测电负荷"),
                ScreeningDecision(label="D", confidence=0.99, target_object="生物韧带载荷", model_role="无", reason="非电力领域噪声"),
                ScreeningDecision(label="A", confidence=0.96, target_object="EV 充电负荷", model_role="Time-MoE 微调预测", reason="二轮确认核心 A 类"),
                ScreeningDecision(label="B", confidence=0.55, target_object="综合能源", model_role="待看全文", reason="二轮仍存疑，转人工复核"),
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            graph = build_screening_agent_graph(llm=llm, checkpoint_path=Path(tmpdir) / "cp.db")
            try:
                config = {"configurable": {"thread_id": "test-hitl-1"}}
                paused = graph.invoke(
                    {
                        "topic": "大模型赋能电力负荷预测",
                        "papers": papers,
                        "enable_round2": True,
                        "enable_hitl": True,
                        "max_workers": 1,
                    },
                    config=config,
                )
                # 确认命中 interrupt，且只把 B 类（paper 2）交给人审，paper 3（D 类）未被二轮浪费 Token
                self.assertIn("__interrupt__", paused)
                pending = paused["__interrupt__"][0].value["pending_review"]
                self.assertEqual(len(pending), 1)
                self.assertEqual(pending[0]["paper_id"], "2")

                # 人工裁定 paper 2 为 C 类后恢复执行
                resumed = resume_screening_review(graph, thread_id="test-hitl-1", overrides={"2": "C"})
                final = resumed["final_results"]
                self.assertEqual(final["1"]["label"], "A")
                self.assertEqual(final["2"]["label"], "C")
                self.assertTrue(final["2"]["human_reviewed"])
                self.assertEqual(final["3"]["label"], "D")
                self.assertEqual(resumed["stats"]["round2_verified_count"], 2)
                self.assertAlmostEqual(resumed["stats"]["human_effort_saved_ratio"], 2 / 3, places=3)
            finally:
                graph.checkpointer.conn.close()

    def test_llm_json_validation_error_feedback_retry(self) -> None:
        """验证结构化输出校验失败时，客户端会把报错回喂给模型并成功自修正。"""
        class FakeCompletions:
            def __init__(self) -> None:
                self.calls = 0
                self.seen_messages: list[list[dict]] = []

            def create(self, **kwargs):
                self.calls += 1
                self.seen_messages.append(list(kwargs["messages"]))
                if self.calls == 1:
                    # 第一次故意返回非法标签 "X" 触发 Pydantic ValidationError
                    content = json.dumps(
                        {
                            "label": "X",
                            "confidence": 0.9,
                            "target_object": "电力负荷",
                            "model_role": "LLM 预测",
                            "reason": "非法标签测试",
                        }
                    )
                else:
                    content = json.dumps(
                        {
                            "label": "A",
                            "confidence": 0.9,
                            "target_object": "电力负荷",
                            "model_role": "LLM 预测",
                            "reason": "已按报错修正为合法标签 A",
                        }
                    )

                class _Msg:
                    def __init__(self, c: str) -> None:
                        self.content = c

                class _Choice:
                    def __init__(self, c: str) -> None:
                        self.message = _Msg(c)

                class _Resp:
                    def __init__(self, c: str) -> None:
                        self.choices = [_Choice(c)]

                return _Resp(content)

        llm = OpenAICompatibleLLM(api_key="test-key", base_url="http://localhost", model="fake")
        fake_comp = FakeCompletions()
        llm.client.chat.completions = fake_comp  # type: ignore[assignment]

        decision = llm.complete_json("sys", "user", ScreeningDecision, max_retries=2)
        self.assertEqual(decision.label, "A")
        self.assertEqual(fake_comp.calls, 2)
        # 确认第二轮消息里确实回喂了校验错误信息
        self.assertIn("校验失败", fake_comp.seen_messages[1][-1]["content"])

    def test_screening_metrics_calculation(self) -> None:
        papers = [
            {"paper_id": "1", "title": "p1", "gold": "A", "gold_pre": "A"},
            {"paper_id": "2", "title": "p2", "gold": "A", "gold_pre": "B"},
            {"paper_id": "3", "title": "p3", "gold": "C", "gold_pre": "C"},
            {"paper_id": "4", "title": "p4", "gold": "D", "gold_pre": "D"},
        ]
        preds = {
            "1": {"label": "A", "reason": "ok"},
            "2": {"label": "C", "reason": "missed"},
            "3": {"label": "A", "reason": "fp"},
            "4": {"label": "D", "reason": "ok"},
        }
        m = compute_a_metrics(papers, preds)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
