"""
agent/llm_planner.py — Optional LLM route planner with safe rule fallback.

The planner asks the LLM for a constrained JSON route decision, then validates it
against a fixed allow-list. It never lets the LLM call arbitrary tools.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal

from src.agent.llm_client import LLMClient

RouteName = Literal["text", "image", "image_to_text_multihop", "out_of_domain"]


@dataclass
class PlanDecision:
    route: RouteName
    reason: str
    tools: list[str] = field(default_factory=list)
    used_llm: bool = False


class LLMPlanner:
    """Constrained optional LLM planner for high-level route selection."""

    ALLOWED_ROUTES: set[str] = {"text", "image", "image_to_text_multihop", "out_of_domain"}
    ROUTE_TO_TOOLS = {
        "text": ["text_search"],
        "image": ["image_search"],
        "image_to_text_multihop": ["image_search", "text_search_multihop"],
        "out_of_domain": [],
    }

    def __init__(self):
        self.llm = LLMClient()

    def plan(self, query: str, has_image: bool = False) -> PlanDecision | None:
        if not self.llm.is_available():
            return None
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a route planner for a medical multimodal RAG agent. "
                    "Return only valid JSON. Choose exactly one route from: "
                    "text, image, image_to_text_multihop, out_of_domain. "
                    "Use image_to_text_multihop when the query asks about an image plus report/caption/explanation. "
                    "Use out_of_domain for non-medical questions. Do not invent tools."
                ),
            },
            {
                "role": "user",
                "content": json.dumps({"query": query, "has_image": has_image}, ensure_ascii=False),
            },
        ]
        try:
            raw = self.llm.generate(messages, temperature=0.0, max_tokens=220).text
            data = self._extract_json(raw)
            route = str(data.get("route", "")).strip()
            if route not in self.ALLOWED_ROUTES:
                return None
            return PlanDecision(
                route=route,  # type: ignore[arg-type]
                reason=str(data.get("reason", "llm_planner"))[:300],
                tools=self.ROUTE_TO_TOOLS[route],
                used_llm=True,
            )
        except Exception:
            return None

    @staticmethod
    def _extract_json(text: str) -> dict:
        text = text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end >= start:
            text = text[start:end + 1]
        return json.loads(text)
