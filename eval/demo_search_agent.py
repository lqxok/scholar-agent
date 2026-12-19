"""在线演示：运行检索规划与歧义自纠偏 Agent（S1 → S2 → S3 + 差集验证）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scholar_agent.llm import OpenAICompatibleLLM  # noqa: E402
from scholar_agent.search_agent import run_search_agent  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="ScholarAgent 检索规划与自纠偏在线演示")
    parser.add_argument(
        "--topic",
        type=str,
        default="大模型赋能电力负荷预测",
        help="科研课题名称",
    )
    parser.add_argument("--max-rounds", type=int, default=3, help="最大迭代轮次")
    parser.add_argument("--max-per-source", type=int, default=10, help="每个开放库拉取样本数")
    args = parser.parse_args()

    llm = OpenAICompatibleLLM()
    result = run_search_agent(
        topic=args.topic,
        llm=llm,
        max_rounds=args.max_rounds,
        max_per_source=args.max_per_source,
    )

    out_path = PROJECT_ROOT / "data" / "processed" / "search_agent_demo.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== 检索规划完成（停止原因：{result['stop_reason']}）===\n")
    print("核心概念组：")
    for g in result["concept_groups"]:
        print(f"  - {g['name']}: 中文={g['zh_terms'][:4]} | 英文={g['en_terms'][:4]}")
    print("\n迭代轨迹：")
    for r in result["rounds"]:
        diff = r["diff_vs_prev"]
        print(
            f"  [{r['round']}] 命中={r['total_hits']} ({r['source_hits']}) | 诊断={r.get('diagnosis')} "
            f"| 差集(+{diff['added_count']} / -{diff['removed_count']})"
        )
        print(f"       检索式: {r['api_query']}")
        print(f"       说明: {r.get('refine_reason', '')}")
    print(f"\n完整 JSON 轨迹已保存至：{out_path}")


if __name__ == "__main__":
    main()
