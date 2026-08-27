"""
scripts/run_llm_agent_smoke.py — Smoke-test LLM-backed Agent synthesis.

Usage in PowerShell:
  $env:OPENROUTER_API_KEY="sk-or-v1-..."
  $env:USE_LLM_SYNTHESIS="1"
  $env:LLM_PROVIDER="openrouter"
  python scripts/run_llm_agent_smoke.py
"""
from __future__ import annotations

import os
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
    print("USE_LLM_SYNTHESIS=", os.environ.get("USE_LLM_SYNTHESIS"))
    print("LLM_PROVIDER=", os.environ.get("LLM_PROVIDER", "openrouter"))
    print("OPENROUTER_API_KEY set=", bool(os.environ.get("OPENROUTER_API_KEY")))

    agent = AgentLoop(
        text_retriever=HybridTextRetriever(use_faiss=True),
        image_retriever=ImageRetriever(use_faiss=True),
    )
    query = "tìm ảnh x-quang ngực có viêm phổi và giải thích ngắn gọn bằng tiếng Việt"
    answer = agent.run(query)
    print("\nQUERY:", query)
    print("ROUTE:", " -> ".join(answer.route_log))
    print("TOOL_CALLS:", answer.tool_calls_used)
    print("\nANSWER:\n", answer.answer)
    print("\nCITATIONS:")
    for c in answer.citations:
        print(f"[{c.ref}] {c.dataset} | {c.global_id} | {c.text_span}")


if __name__ == "__main__":
    main()
