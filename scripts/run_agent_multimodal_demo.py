"""
scripts/run_agent_multimodal_demo.py — Run AgentLoop with local text + image retrievers.

Usage:
  python scripts/run_agent_multimodal_demo.py --query "Show images similar to pneumonia chest xray"
  python scripts/run_agent_multimodal_demo.py --query "Find similar medical images" --image path/to/image.jpg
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
from src.retrieval.image_retriever import ImageRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent multimodal demo with local retrievers")
    parser.add_argument("--query", required=True)
    parser.add_argument("--image", default=None, help="Optional query image path")
    parser.add_argument("--no-text", action="store_true", help="Disable text fallback retriever")
    parser.add_argument("--no-image", action="store_true", help="Disable image retriever")
    args = parser.parse_args()

    text_retriever = None if args.no_text else HybridTextRetriever(use_faiss=True)
    image_retriever = None if args.no_image else ImageRetriever(use_faiss=True)
    agent = AgentLoop(text_retriever=text_retriever, image_retriever=image_retriever)
    answer = agent.run(args.query, image_path=args.image)

    print("QUERY:", answer.query)
    if args.image:
        print("INPUT_IMAGE:", args.image)
    print("ROUTE:", " -> ".join(answer.route_log))
    print("CONFIDENCE:", answer.confidence)
    print("TOOL_CALLS:", answer.tool_calls_used)
    print("\nANSWER:\n" + answer.answer)
    print("\nCITATIONS:")
    for c in answer.citations:
        print(f"  [{c.ref}] {c.dataset} | {c.global_id} | record={c.record_id}")
        if c.image_path:
            print(f"      image={c.image_path}")
        if c.text_span:
            print(f"      text={c.text_span[:180]}")


if __name__ == "__main__":
    main()
