"""
scripts/search_image_cli.py — Quick local image retrieval smoke test.

Supports:
  - text-to-image search with BiomedCLIP text tower
  - image-to-image search with BiomedCLIP image tower

Usage:
  python scripts/search_image_cli.py --query "Find chest xray images with pneumonia"
  python scripts/search_image_cli.py --image path/to/image.jpg --query "Find similar medical images"
  python scripts/search_image_cli.py --query "pleural effusion chest radiograph" --json-out reports/image_search_smoke.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.retrieval.image_retriever import ImageRetriever


def candidate_to_dict(candidate) -> dict:
    return {
        "global_id": candidate.global_id,
        "dataset": candidate.dataset,
        "score": candidate.score,
        "text_snippet": candidate.text_snippet,
        "image_path": candidate.image_path,
        "cui": candidate.cui or [],
    }


def print_results(results: list[dict]) -> None:
    for i, item in enumerate(results, 1):
        text = (item.get("text_snippet") or "").replace("\n", " ")
        if len(text) > 260:
            text = text[:257] + "..."
        print(f"\n[{i}] score={item['score']:.4f}")
        print(f"    id      : {item['global_id']}")
        print(f"    dataset : {item['dataset']}")
        print(f"    image   : {item.get('image_path') or '-'}")
        print(f"    text    : {text}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Search local image FAISS index from CLI")
    parser.add_argument("--query", default="Find similar medical images", help="Text query for text-to-image search")
    parser.add_argument("--image", default=None, help="Optional image path for image-to-image search")
    parser.add_argument("--top-k", type=int, default=config.RETRIEVAL_TOP_K_FINAL)
    parser.add_argument("--json-out", default=None, help="Optional path to write a JSON smoke report")
    args = parser.parse_args()

    retriever = ImageRetriever(use_faiss=True)
    started = time.time()
    if args.image:
        result = retriever.search_by_image(args.image, top_k=args.top_k)
        mode = "image_to_image"
    else:
        result = retriever.search_by_text(args.query, top_k=args.top_k)
        mode = "text_to_image"
    elapsed_ms = (time.time() - started) * 1000

    rows = [candidate_to_dict(c) for c in result.candidates]
    report = {
        "mode": mode,
        "query": args.query,
        "image": args.image,
        "top_k": args.top_k,
        "latency_ms": elapsed_ms,
        "tool_latency_ms": result.latency_ms,
        "index_dir": str(config.PIPELINE_OUTPUT_DIR / "indexes"),
        "result_count": len(rows),
        "results": rows,
    }

    print(f"MODE: {mode}")
    print(f"QUERY: {args.query}")
    if args.image:
        print(f"IMAGE: {args.image}")
    print(f"RESULTS: {len(rows)}")
    print_results(rows)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nReport written: {out_path}")


if __name__ == "__main__":
    main()
