"""
scripts/run_m3_agent_tests.py — PROJECT_GUIDE M3 smoke/regression tests.

Covers:
- single-hop text route
- single-hop image route
- true multi-hop image -> text route
- fake citation rejection
- circuit-breaker / out-of-domain behavior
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
from src.agent.citation_binder import CitationBinder
from src.retrieval.hybrid_text import HybridTextRetriever
from src.retrieval.image_retriever import ImageRetriever
from src.schema import Citation

REPORT_PATH = PROJECT_ROOT / "reports" / "m3_agent_tests.json"


def make_agent() -> AgentLoop:
    return AgentLoop(
        text_retriever=HybridTextRetriever(use_faiss=True),
        image_retriever=ImageRetriever(use_faiss=True),
    )


def assert_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_case(name: str, fn) -> dict:
    try:
        result = fn()
        return {"name": name, "status": "PASS", **result}
    except Exception as exc:  # noqa: BLE001 - test runner should capture all failures
        return {"name": name, "status": "FAIL", "error": repr(exc)}


def test_single_hop_text(agent: AgentLoop) -> dict:
    answer = agent.run("What is the treatment for pneumonia?")
    assert_true(answer.tool_calls_used == 1, "text route should use one tool call")
    assert_true(any("text_search" in step for step in answer.route_log), "route should include text_search")
    assert_true(len(answer.citations) > 0, "text route should return citations")
    return {
        "tool_calls": answer.tool_calls_used,
        "route_log": answer.route_log,
        "citation_count": len(answer.citations),
        "top_citation": answer.citations[0].global_id if answer.citations else None,
    }


def test_single_hop_image(agent: AgentLoop) -> dict:
    answer = agent.run("Find chest xray images with pneumonia")
    assert_true(answer.tool_calls_used == 1, "image route should use one tool call")
    assert_true(any("image_search" in step for step in answer.route_log), "route should include image_search")
    assert_true(len(answer.citations) > 0, "image route should return citations")
    top_text = answer.citations[0].text_span or ""
    assert_true("pneumonia" in top_text.lower(), "top image citation should mention pneumonia after rerank")
    return {
        "tool_calls": answer.tool_calls_used,
        "route_log": answer.route_log,
        "citation_count": len(answer.citations),
        "top_text": top_text[:180],
    }


def test_multihop(agent: AgentLoop) -> dict:
    query = (
        "For this chest X-ray, first retrieve the matching image and then use its "
        "linked report to determine whether pleural effusion is described."
    )
    answer = agent.run(query)
    assert_true(answer.tool_calls_used >= 2, "multi-hop should use at least two tool calls")
    assert_true(any("image_search" in step for step in answer.route_log), "multi-hop should start with image_search")
    assert_true(any("text_search_multihop" in step for step in answer.route_log), "multi-hop should include text_search_multihop")
    assert_true(len(answer.citations) > 0, "multi-hop should return citations")
    return {
        "tool_calls": answer.tool_calls_used,
        "route_log": answer.route_log,
        "citation_count": len(answer.citations),
        "top_text": (answer.citations[0].text_span or "")[:180],
    }


def test_fake_citation_rejection(agent: AgentLoop) -> dict:
    answer = agent.run("Find chest xray images with pneumonia")
    fake = Citation(ref=999, global_id="fake:main:not-real", dataset="roco", record_id="not-real")
    binder = CitationBinder()
    ok, errors = binder.validate([fake], [])
    assert_true(not ok, "fake citation should be rejected")
    assert_true(errors, "fake citation rejection should include errors")
    return {
        "fake_ok": ok,
        "fake_errors": errors,
        "note": "AnswerSynthesizer uses auto_bind(candidates), so normal citations are generated only from retrieved candidates.",
    }


def test_circuit_breaker(agent: AgentLoop) -> dict:
    answer = agent.run("What is the weather and stock price in Tokyo tomorrow?")
    assert_true(answer.tool_calls_used == 0, "out-of-domain should not call retrieval tools")
    assert_true(answer.confidence == "low", "out-of-domain should be low confidence")
    assert_true(any("out_of_domain" in step for step in answer.route_log), "route should record out_of_domain")
    return {
        "tool_calls": answer.tool_calls_used,
        "route_log": answer.route_log,
        "confidence": answer.confidence,
    }


def main() -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    agent = make_agent()
    tests = [
        ("single_hop_text", lambda: test_single_hop_text(agent)),
        ("single_hop_image", lambda: test_single_hop_image(agent)),
        ("multi_hop_image_to_text", lambda: test_multihop(agent)),
        ("fake_citation_rejection", lambda: test_fake_citation_rejection(agent)),
        ("circuit_breaker_out_of_domain", lambda: test_circuit_breaker(agent)),
    ]
    results = [run_case(name, fn) for name, fn in tests]
    report = {
        "total": len(results),
        "passed": sum(1 for r in results if r["status"] == "PASS"),
        "failed": sum(1 for r in results if r["status"] == "FAIL"),
        "results": results,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
