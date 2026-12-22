"""Step 3 多语言神经网络 Embedding 混合检索 RAG、防幻觉校验与 Web 工作台单元测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scholar_agent.rag import (  # noqa: E402
    DEFAULT_EMBEDDING_MODEL,
    HybridLiteratureRAG,
    verify_citations,
)
from scholar_agent.web_app import create_app  # noqa: E402


class FakeMultilingualEmbedder:
    """确定性轻量测试编码器（用于秒级离线单测，模拟跨语种语义对齐）。"""

    model_name = "fake-multilingual-test"

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            low = t.lower()
            v = np.array(
                [
                    1.0 if any(k in low for k in ("深圳", "充电", "shenzhen", "charging", "time-moe")) else 0.05,
                    1.0 if any(k in low for k in ("分行业", "timesfm")) else 0.05,
                    1.0 if any(k in low for k in ("数据中心", "制冷", "cooling", "hyperload")) else 0.05,
                ],
                dtype=np.float32,
            )
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.asarray(vecs, dtype=np.float32)


class FakeAnswerLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def complete_text(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2) -> str:
        return self.reply

    def complete_json(self, *args, **kwargs):
        raise NotImplementedError


class Step3RAGAndWebTests(unittest.TestCase):
    def setUp(self) -> None:
        self.papers = [
            {
                "paper_id": "2",
                "title": "Parameter-Efficient Fine-Tuning of Time-Series Foundation Models for Electric Vehicle Charging Load Forecasting",
                "year": "2026",
                "doi": "10.1109/access.2026.3697488",
                "sources": "IEEE+WoS",
                "abstract": "Fine-tuned Time-MoE with LoRA reduces trainable parameters to 0.26% and lowers WMAPE by 21.3% across 275 charging stations in Shenzhen.",
            },
            {
                "paper_id": "129",
                "title": "基于时间序列大模型微调的分行业电力负荷预测",
                "year": "2026",
                "doi": "",
                "sources": "CNKI",
                "abstract": "选用预训练时间序列基础模型 TimesFM 2.5 200M，在冻结主体参数下对分行业用电负荷进行微调预测。",
            },
            {
                "paper_id": "449",
                "title": "HyperLoad: A Cross-Modality Enhanced Large Language Model-Based Framework for Green Data Center Cooling Load Prediction",
                "year": "2025",
                "doi": "",
                "sources": "arXiv",
                "abstract": "HyperLoad predicts cooling load for green data centers using cross-modality LLM representation.",
            },
        ]
        self.rag = HybridLiteratureRAG(self.papers, embedder=FakeMultilingualEmbedder())

    def test_hybrid_rag_retrieves_english_paper_for_chinese_query_without_glossary(self) -> None:
        # 纯多语言向量模式：纯中文问句也能把对应英文论文 #2 排第一
        vec_hits = self.rag.search("深圳电动汽车充电站负荷预测微调效果如何？", top_k=3, mode="vector")
        self.assertEqual(vec_hits[0].paper_id, "2")

        # 混合模式（BM25 + 多语言向量 + RRF）：含模型专名时稳居第一，且父文档回溯返回完整摘要
        hits = self.rag.search("深圳电动汽车充电站 Time-MoE 微调效果如何？", top_k=3, mode="hybrid")
        self.assertEqual(hits[0].paper_id, "2")
        self.assertIn("0.26%", hits[0].snippet)
        self.assertIn("21.3%", hits[0].snippet)

    def test_citation_verifier_passes_valid_and_catches_fabricated_ids(self) -> None:
        ok = verify_citations("深圳 275 个充电站误差降低 21.3% [#2]。", allowed_ids={"2", "129"})
        self.assertTrue(ok.passed)
        self.assertEqual(ok.valid_ids, ["2"])
        self.assertEqual(ok.invalid_ids, [])

        bad = verify_citations("根据 [#2] 和编造文献 [#9999] 的结果。", allowed_ids={"2", "129"})
        self.assertFalse(bad.passed)
        self.assertEqual(bad.invalid_ids, ["9999"])
        self.assertAlmostEqual(bad.citation_valid_rate, 0.5)

        refusal = verify_citations("当前核心文献库未提供相关证据，无法回答该问题。", allowed_ids={"2"})
        self.assertTrue(refusal.is_refusal)
        self.assertTrue(refusal.passed)

    def test_rag_end_to_end_answer_and_grounding(self) -> None:
        fake_llm = FakeAnswerLLM("在深圳 275 个充电站实验中，LoRA 参数仅占 0.26%，误差降低 21.3% [#2]。")
        ans = self.rag.answer_question("深圳充电站微调误差降幅多少？", llm=fake_llm, top_k=2)
        self.assertTrue(ans.verification.passed)
        self.assertEqual(ans.verification.valid_ids, ["2"])

    def test_fastapi_workbench_endpoints_with_real_multilingual_embedding(self) -> None:
        app = create_app()
        with TestClient(app) as client:
            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            body = health.json()
            self.assertEqual(body["status"], "ok")
            self.assertEqual(body["embedding_model"], DEFAULT_EMBEDDING_MODEL)
            self.assertEqual(body["embedding_dim"], 384)
            self.assertGreaterEqual(body["core_papers"], 97)

            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("ScholarAgent", home.text)

            sr = client.post(
                "/api/rag/search",
                json={"query": "深圳电动汽车充电站微调", "top_k": 5, "mode": "hybrid"},
            )
            self.assertEqual(sr.status_code, 200)
            hit_ids = [h["paper_id"] for h in sr.json()["hits"]]
            self.assertIn("2", hit_ids)

            hitl = client.post("/api/hitl/decision", json={"paper_id": "101", "decision": "C"})
            self.assertEqual(hitl.status_code, 200)
            self.assertEqual(hitl.json()["decision"], "C")


if __name__ == "__main__":
    unittest.main()
