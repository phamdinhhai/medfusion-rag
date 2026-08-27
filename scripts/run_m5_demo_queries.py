"""
scripts/run_m5_demo_queries.py — Run the five stable M5 demo queries and save results.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.agent_loop import AgentLoop
from src.retrieval.hybrid_text import HybridTextRetriever
from src.retrieval.image_retriever import ImageRetriever

REPORT_PATH = PROJECT_ROOT / "reports" / "m5_demo_query_results.json"

DEMO_QUERIES = [
    {
        "name": "Text QA",
        "query": "What is the treatment for pneumonia?",
        "expected_route_contains": "text_search",
    },
    {
        "name": "Disease-specific image search",
        "query": "Find chest xray images with pneumonia",
        "expected_route_contains": "image_search",
    },
    {
        "name": "Concept/CUI image search",
        "query": "Find ROCO concept images with C0041618",
        "expected_route_contains": "image_search",
    },
    {
        "name": "Multi-hop image-to-text",
        "query": "For this chest X-ray, first retrieve the matching image and then use its linked report to determine whether pleural effusion is described.",
        "expected_route_contains": "text_search_multihop",
    },
    {
        "name": "Circuit breaker",
        "query": "What is the weather and stock price in Tokyo tomorrow?",
        "expected_route_contains": "out_of_domain",
    },
]


def main() -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    agent = AgentLoop(
        text_retriever=HybridTextRetriever(use_faiss=True),
        image_retriever=ImageRetriever(use_faiss=True),
    )

    rows = []
    for item in DEMO_QUERIES:
        answer = agent.run(item["query"])
        route = " -> ".join(answer.route_log)
        ok = item["expected_route_contains"] in route
        rows.append({
            "name": item["name"],
            "query": item["query"],
            "status": "PASS" if ok else "CHECK",
            "route_log": answer.route_log,
            "tool_calls": answer.tool_calls_used,
            "confidence": answer.confidence,
            "answer_preview": answer.answer[:700],
            "citations": [c.model_dump() for c in answer.citations],
        })

    report = {
        "total": len(rows),
        "passed": sum(1 for r in rows if r["status"] == "PASS"),
        "results": rows,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["passed"] != report["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
