"""
scripts/run_agent_smoke.py — Smoke test bounded agent components without dense vectors.

This validates:
  - QueryClassifier routing
  - AgentLoop control flow
  - AnswerSynthesizer extractive fallback
  - CitationBinder provenance safety

Usage:
  python scripts/run_agent_smoke.py
"""
from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.agent_loop import AgentLoop
from src.schema import CandidateItem, ToolResult


class DummyTextRetriever:
    def search(self, query: str, top_k: int = 5) -> ToolResult:
        return ToolResult(
            tool_name="dummy_text_search",
            candidates=[
                CandidateItem(
                    global_id="mimic_cxr:main:main-0",
                    dataset="mimic_cxr",
                    score=0.91,
                    text_snippet="Mild left basilar opacity may represent atelectasis or early infiltrate.",
                    image_path="data/mimic_cxr/images/example.jpg",
                    chunk_id="mimic_cxr:main:main-0:chunk:0",
                    char_start=0,
                    char_end=75,
                )
            ][:top_k],
            latency_ms=1.0,
        )


class DummyImageRetriever:
    def search_by_text(self, query: str, top_k: int = 5) -> ToolResult:
        return ToolResult(
            tool_name="dummy_image_search_by_text",
            candidates=[
                CandidateItem(
                    global_id="vqa_rad:train:train-0",
                    dataset="vqa_rad",
                    score=0.88,
                    text_snippet="Question asks whether regions of the brain are infarcted; answer is yes.",
                    image_path="data/vqa_rad/images/example.jpg",
                )
            ][:top_k],
            latency_ms=1.0,
        )

    def search_by_image(self, image_path: str, top_k: int = 5) -> ToolResult:
        return ToolResult(
            tool_name="dummy_image_search_by_image",
            candidates=[
                CandidateItem(
                    global_id="pathvqa:train:pathvqa-train-0",
                    dataset="pathvqa",
                    score=0.86,
                    text_snippet="Pathology image linked to liver stem cells in the canals of Hering.",
                    image_path=image_path,
                )
            ][:top_k],
            latency_ms=1.0,
        )


def main() -> None:
    agent = AgentLoop(text_retriever=DummyTextRetriever(), image_retriever=DummyImageRetriever())

    cases = [
        ("What findings suggest pneumonia in a chest xray?", None),
        ("Are there infarcted brain regions in this image?", None),
        ("What is shown in this pathology image?", "data/pathvqa/images/train/pathvqa-train-0.jpg"),
        ("What is the weather today?", None),
    ]

    for query, image_path in cases:
        answer = agent.run(query, image_path=image_path)
        print("\n" + "=" * 80)
        print(f"QUERY: {query}")
        print(f"IMAGE: {image_path or '-'}")
        print("ROUTE:", " -> ".join(answer.route_log))
        print("CONF:", answer.confidence)
        print("ANSWER:")
        print((answer.answer or "").encode("utf-8", errors="replace").decode("utf-8"))
        print("CITATIONS:")
        for c in answer.citations:
            print(f"  [{c.ref}] {c.dataset} | {c.global_id} | record={c.record_id}")


if __name__ == "__main__":
    main()
