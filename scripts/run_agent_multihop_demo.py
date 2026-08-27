"""
scripts/run_agent_multihop_demo.py — Smoke-test true image -> text multi-hop route.
"""
from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.agent_loop import AgentLoop
from src.retrieval.hybrid_text import HybridTextRetriever
from src.retrieval.image_retriever import ImageRetriever


def main() -> None:
    query = (
        "For this chest X-ray, first retrieve the matching image and then use its "
        "linked report to determine whether pleural effusion is described."
    )
    agent = AgentLoop(
        text_retriever=HybridTextRetriever(use_faiss=True),
        image_retriever=ImageRetriever(use_faiss=True),
    )
    answer = agent.run(query)
    print(f"QUERY: {answer.query}")
    print(f"ROUTE: {' -> '.join(answer.route_log)}")
    print(f"TOOL_CALLS: {answer.tool_calls_used}")
    print("\nANSWER:")
    print(answer.answer)
    print("\nCITATIONS:")
    for c in answer.citations:
        print(f"  [{c.ref}] {c.dataset} | {c.global_id} | record={c.record_id}")
        if c.image_path:
            print(f"      image={c.image_path}")
        if c.text_span:
            print(f"      text={c.text_span[:220]}")


if __name__ == "__main__":
    main()
