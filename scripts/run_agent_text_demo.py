"""
scripts/run_agent_text_demo.py — Run AgentLoop with real local FAISS+BM25 text retriever.

Usage:
  python scripts/run_agent_text_demo.py --query "What findings suggest pneumonia?"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.agent_loop import AgentLoop
from src.retrieval.hybrid_text import HybridTextRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent text demo with real local retriever")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    retriever = HybridTextRetriever(use_faiss=True)
    agent = AgentLoop(text_retriever=retriever)
    answer = agent.run(args.query)

    print("QUERY:", answer.query)
    print("ROUTE:", " -> ".join(answer.route_log))
    print("CONFIDENCE:", answer.confidence)
    print("\nANSWER:\n" + answer.answer)
    print("\nCITATIONS:")
    for c in answer.citations:
        print(f"  [{c.ref}] {c.dataset} | {c.global_id} | record={c.record_id}")
        if c.image_path:
            print(f"      image={c.image_path}")


if __name__ == "__main__":
    main()
