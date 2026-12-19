"""Step 1 清洗与三级跨库去重单元测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scholar_agent.cleaning import clean_doi, clean_papers, sanitize_abstract  # noqa: E402
from scholar_agent.dedup import deduplicate_papers  # noqa: E402
from scholar_agent.models import RawPaper  # noqa: E402


class CleaningAndDedupTests(unittest.TestCase):
    def test_fake_degree_doi_is_filtered_and_not_merged(self) -> None:
        raw = [
            RawPaper(0, "CNKI", "基于大模型的电力负荷预测研究A", doi="硕士", year="2025"),
            RawPaper(1, "CNKI", "基于时序基础模型的微电网调度B", doi="硕士", year="2025"),
            RawPaper(2, "万方", "完全不同的另一篇博士论文C", doi="博士", year="2026"),
        ]
        cleaned, stats = clean_papers(raw)
        self.assertEqual(stats.invalid_doi_filtered, 3)
        deduped, summary = deduplicate_papers(cleaned)
        self.assertEqual(summary.output_count, 3)
        self.assertEqual(len(deduped), 3)

    def test_valid_doi_variants_normalize_and_merge(self) -> None:
        doi1, rej1 = clean_doi("https://doi.org/10.1109/ACCESS.2025.3648056.")
        doi2, rej2 = clean_doi("DOI: 10.1109/access.2025.3648056")
        self.assertEqual(doi1, "10.1109/access.2025.3648056")
        self.assertEqual(doi1, doi2)
        self.assertEqual(rej1, "")
        self.assertEqual(rej2, "")

    def test_corrupted_tsv_bleed_abstract_is_sanitized(self) -> None:
        dirty = "这是正常的摘要正文。\t关键词A;关键词B\t\t\t" + ("乱码串行内容" * 2000)
        cleaned, corrupted, _ = sanitize_abstract(dirty)
        self.assertTrue(corrupted)
        self.assertEqual(cleaned, "这是正常的摘要正文。")

    def test_html_entity_typo_is_cleaned(self) -> None:
        cleaned, _, changed = sanitize_abstract("despite a 103 & times; reduction in data")
        self.assertTrue(changed)
        self.assertIn("103 × reduction", cleaned)

    def test_preprint_and_published_version_fuzzy_merge(self) -> None:
        raw = [
            RawPaper(
                0,
                "WoS",
                "RSynLLM: A risk-aware routing mixture-of-experts large language model for multi-energy load forecasting in large-scale distribution networks",
                year="2025",
                doi="10.1016/j.apenergy.2025.127227",
                abstract="Published abstract.",
            ),
            RawPaper(
                1,
                "GS",
                "Rsynllm: A Risk-Aware Routing Mixture-of-Experts Large Language Model for Multi-Energy Load Forecasting in Large-Scale Power Distribution Networks",
                year="2025",
                doi="10.2139/ssrn.5383271",
                abstract="",
            ),
        ]
        cleaned, _ = clean_papers(raw)
        deduped, summary = deduplicate_papers(cleaned)
        self.assertEqual(summary.output_count, 1)
        self.assertEqual(summary.stage3_fuzzy_merges, 1)
        # 保留正式期刊 DOI 而非 SSRN 预印本 DOI
        self.assertEqual(deduped[0].doi, "10.1016/j.apenergy.2025.127227")
        self.assertEqual(deduped[0].abstract, "Published abstract.")

    def test_distinct_formal_dois_prevent_false_fuzzy_merge(self) -> None:
        raw = [
            RawPaper(
                0,
                "IEEE",
                "Short-Term Electricity Load Forecasting Using Large Language Models Part I",
                year="2025",
                doi="10.1109/tpwrs.2025.1111111",
            ),
            RawPaper(
                1,
                "IEEE",
                "Short-Term Electricity Load Forecasting Using Large Language Models Part II",
                year="2025",
                doi="10.1109/tpwrs.2025.2222222",
            ),
        ]
        cleaned, _ = clean_papers(raw)
        deduped, summary = deduplicate_papers(cleaned)
        self.assertEqual(summary.output_count, 2)
        self.assertEqual(summary.stage3_fuzzy_merges, 0)

    def test_shifted_abstract_in_doi_column_is_rescued(self) -> None:
        long_abs = "电力负荷预测关乎电网运行的经济性和安全性，本文提出一种结合误差修正的短期负荷预测方法，在多个真实场景中显著降低了预测误差。" * 2
        raw = [
            RawPaper(
                0,
                "万方",
                "基于ECM-CLPO-TLB模型的电力负荷短期预测研究",
                year="2024",
                doi=long_abs,
                abstract="TM715(输配电工程、电力网及电力系统)",
            )
        ]
        cleaned, stats = clean_papers(raw)
        self.assertEqual(stats.invalid_doi_filtered, 1)
        self.assertEqual(stats.shifted_abstract_rescued, 1)
        self.assertEqual(cleaned[0].doi, "")
        self.assertTrue(cleaned[0].abstract.startswith("电力负荷预测关乎电网运行"))


if __name__ == "__main__":
    unittest.main()
