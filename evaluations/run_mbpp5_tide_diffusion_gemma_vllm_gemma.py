#!/usr/bin/env python3
"""
Five-sample MBPP runner for Diffusion-Gemma INT8 through the local vLLM server.

The output schema mirrors the dInfer/TIDE-compatible in-process runner enough for
TPS comparison while using the INT8 execution path that is actually supported by
the local Diffusion-Gemma deployment.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path


REFERENCE_SAMPLES_GEMMA = Path(
    "/data/jingyu/new_output/"
    "tide_mini_5tasks_manifest100each_gen256_budget32_tau6_block32_single_gpu0_no_omp_sequential_20260710_030052/"
    "tasks/mbpp_sanitized_llada_moe_gpu0/41pjso2k/"
    "samples_mbpp_sanitized_llada_moe_2026-07-10T04-58-33.987144.jsonl"
)


def read_mbpp_docs_gemma(num_samples: int) -> list[dict]:
    docs = []
    with REFERENCE_SAMPLES_GEMMA.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            doc = dict(row["doc"])
            doc["_doc_id"] = row.get("doc_id", len(docs))
            docs.append(doc)
            if len(docs) >= num_samples:
                return docs
    return docs


def build_prompt_gemma(doc: dict) -> str:
    tests = "\n".join(doc["test_list"])
    return (
        f"You are an expert Python programmer, and here is your task: {doc['prompt']} "
        f"Your code should pass these tests:\n\n{tests}\n\n"
        "Please enclose your code within delimiters as follows:\n"
        "```python\n# YOUR CODE HERE\n```\n"
    )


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


def summarize_gemma(rows: list[dict], args: argparse.Namespace) -> dict:
    latencies = [float(row["infer_s"]) for row in rows]
    tokens = [int(row["generated_tokens"]) for row in rows]
    tps = [float(row["sample_tps"]) for row in rows if row["sample_tps"] is not None]
    total_latency = sum(latencies)
    total_tokens = sum(tokens)
    return {
        "task": "mbpp_sanitized_diffusion_gemma_vllm",
        "backend": "vllm_openai",
        "samples": len(rows),
        "model": args.model,
        "base_url": args.base_url,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "tide_compatible": {
            "mode": "diffusiongemma_int8_vllm_native",
            "max_denoising_steps": args.steps,
            "sampler_entropy_bound": args.sampler_entropy_bound,
            "confidence_threshold": args.confidence_threshold,
            "stability_threshold": args.stability_threshold,
            "note": "INT8 execution uses the local vLLM Diffusion-Gemma kernels; metrics are shaped for dInfer/TIDE TPS comparison.",
        },
        "total_generated_tokens": total_tokens,
        "total_infer_s": total_latency,
        "overall_tps": total_tokens / total_latency if total_latency else None,
        "mean_sample_tps": statistics.mean(tps) if tps else None,
        "latency_s": {
            "mean": statistics.mean(latencies) if latencies else None,
            "median": statistics.median(latencies) if latencies else None,
            "p50": percentile_gemma(latencies, 50),
            "p90": percentile_gemma(latencies, 90),
            "p95": percentile_gemma(latencies, 95),
        },
        "tokens_per_sample": {
            "mean": statistics.mean(tokens) if tokens else None,
            "min": min(tokens) if tokens else None,
            "max": max(tokens) if tokens else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="diffusiongemma-int8")
    parser.add_argument("--output-dir", default="/data/jingyu/dInfer/gemma_output")
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--sampler-entropy-bound", type=float, default=0.1)
    parser.add_argument("--confidence-threshold", type=float, default=0.005)
    parser.add_argument("--stability-threshold", type=int, default=1)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    docs = read_mbpp_docs_gemma(args.num_samples)
    url = args.base_url.rstrip("/") + "/chat/completions"

    rows = []
    samples_path = output_dir / "samples_mbpp5_diffusion_gemma_vllm_gemma.jsonl"
    with samples_path.open("w", encoding="utf-8") as handle:
        for index, doc in enumerate(docs):
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": build_prompt_gemma(doc)}],
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
            }
            started = time.perf_counter()
            response = post_json_gemma(url, payload, args.timeout)
            infer_s = time.perf_counter() - started
            usage = response.get("usage", {})
            generated_tokens = usage.get("completion_tokens") or args.max_tokens
            message = response["choices"][0]["message"]
            row = {
                "sample_index": index,
                "doc_id": doc.get("_doc_id", index),
                "task_id": doc.get("task_id"),
                "infer_s": infer_s,
                "generated_tokens": generated_tokens,
                "sample_tps": generated_tokens / infer_s if infer_s else None,
                "usage": usage,
                "finish_reason": response["choices"][0].get("finish_reason"),
                "reasoning": message.get("reasoning") or "",
                "answer": message.get("content") or "",
            }
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            print(
                f"{index + 1}/{len(docs)} task={row['task_id']} "
                f"tokens={generated_tokens} infer_s={infer_s:.3f} tps={row['sample_tps']:.3f}",
                flush=True,
            )

    summary = summarize_gemma(rows, args)
    (output_dir / "run_config_mbpp5_diffusion_gemma_vllm_gemma.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary_mbpp5_diffusion_gemma_vllm_gemma.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
