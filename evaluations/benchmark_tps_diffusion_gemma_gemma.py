#!/usr/bin/env python3
"""
OpenAI-compatible TPS benchmark for Diffusion-Gemma INT8 under dInfer.

This targets the local vLLM server from /data/jingyu/diffusiongemma-int8-vllm,
which is the currently working path for the INT8 checkpoint.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path


def post_json_gemma(url: str, payload: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def percentile_gemma(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * pct / 100.0
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def summarize_gemma(rows: list[dict]) -> dict:
    latencies = [row["latency_s"] for row in rows]
    tokens = [row["completion_tokens"] for row in rows]
    tps = [row["tokens_per_second"] for row in rows]
    total_latency = sum(latencies)
    total_tokens = sum(tokens)
    return {
        "samples": len(rows),
        "total_latency_s": total_latency,
        "total_completion_tokens": total_tokens,
        "overall_tps": total_tokens / total_latency if total_latency else None,
        "latency_s": {
            "mean": statistics.mean(latencies) if latencies else None,
            "median": statistics.median(latencies) if latencies else None,
            "p50": percentile_gemma(latencies, 50),
            "p90": percentile_gemma(latencies, 90),
            "p95": percentile_gemma(latencies, 95),
        },
        "tokens_per_second_per_request": {
            "mean": statistics.mean(tps) if tps else None,
            "median": statistics.median(tps) if tps else None,
            "p50": percentile_gemma(tps, 50),
            "p90": percentile_gemma(tps, 90),
            "p95": percentile_gemma(tps, 95),
        },
        "metric_definitions": {
            "overall_tps": "sum(completion_tokens) / sum(request_latency_s)",
            "tokens_per_second_per_request": "completion_tokens / request_latency_s per request",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="diffusiongemma-int8")
    parser.add_argument("--prompt", default="Complete this Python function:\n\ndef add(a, b):\n    ")
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    samples_path = args.out / "samples_diffusion_gemma_gemma.jsonl"
    url = args.base_url.rstrip("/") + "/chat/completions"

    with samples_path.open("w", encoding="utf-8") as handle:
        for index in range(args.num_samples):
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": args.prompt}],
                "max_tokens": args.max_tokens,
                "temperature": 0,
            }
            started = time.perf_counter()
            response = post_json_gemma(url, payload, args.timeout)
            latency_s = time.perf_counter() - started
            usage = response.get("usage", {})
            completion_tokens = usage.get("completion_tokens") or args.max_tokens
            row = {
                "sample_index": index,
                "latency_s": latency_s,
                "completion_tokens": completion_tokens,
                "tokens_per_second": completion_tokens / latency_s if latency_s else None,
                "usage": usage,
                "finish_reason": response["choices"][0].get("finish_reason"),
                "text": response["choices"][0]["message"].get("content") or "",
            }
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            print(
                f"{index + 1}/{args.num_samples} latency={latency_s:.3f}s "
                f"tps={row['tokens_per_second']:.3f}",
                flush=True,
            )

    summary = summarize_gemma(rows)
    (args.out / "summary_diffusion_gemma_gemma.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
