#!/usr/bin/env python3
"""
Five-sample MBPP runner for dInfer's Diffusion-Gemma TIDE-compatible adapter.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoConfig

from dinfer.model.modeling_diffusion_gemma_gemma import (
    DiffusionGemmaModelLMGemma,
    load_diffusion_gemma_tokenizer_gemma,
)


REFERENCE_SAMPLES_GEMMA = Path(
    "/data/jingyu/new_output/"
    "tide_mini_5tasks_manifest100each_gen256_budget32_tau6_block32_single_gpu0_no_omp_sequential_20260710_030052/"
    "tasks/mbpp_sanitized_llada_moe_gpu0/41pjso2k/"
    "samples_mbpp_sanitized_llada_moe_2026-07-10T04-58-33.987144.jsonl"
)


def read_local_mbpp_docs_gemma(num_samples: int) -> list[dict]:
    if REFERENCE_SAMPLES_GEMMA.exists():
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

    from datasets import load_dataset

    dataset = load_dataset(
        "json",
        data_files=(
            "https://huggingface.co/datasets/Muennighoff/mbpp/resolve/main/"
            "data/sanitized-mbpp.json"
        ),
        split="train",
    )
    return [dict(dataset[index]) | {"_doc_id": index} for index in range(num_samples)]


def build_prompt_gemma(doc: dict) -> str:
    tests = "\n".join(doc["test_list"])
    return (
        f"You are an expert Python programmer, and here is your task: {doc['prompt']} "
        f"Your code should pass these tests:\n\n{tests}\n\n"
        "Please enclose your code within delimiters as follows:\n"
        "```python\n# YOUR CODE HERE\n```\n"
    )


def mean_gemma(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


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


def json_safe_gemma(value):
    if dataclasses.is_dataclass(value):
        return json_safe_gemma(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): json_safe_gemma(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_gemma(item) for item in value]
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "__dict__"):
        return json_safe_gemma(vars(value))
    return str(value)


def summarize_gemma(rows: list[dict], placement: dict) -> dict:
    latencies = [float(row["infer_s"]) for row in rows]
    tokens = [int(row["generated_tokens"]) for row in rows]
    tps = [float(row["sample_tps"]) for row in rows if row["sample_tps"] is not None]
    total_latency = sum(latencies)
    total_tokens = sum(tokens)
    return {
        "task": "mbpp_sanitized_diffusion_gemma",
        "samples": len(rows),
        "total_generated_tokens": total_tokens,
        "total_infer_s": total_latency,
        "overall_tps": total_tokens / total_latency if total_latency else None,
        "mean_sample_tps": mean_gemma(tps),
        "latency_s": {
            "mean": mean_gemma(latencies),
            "median": statistics.median(latencies) if latencies else None,
            "p50": percentile_gemma(latencies, 50),
            "p90": percentile_gemma(latencies, 90),
            "p95": percentile_gemma(latencies, 95),
        },
        "tokens_per_sample": {
            "mean": mean_gemma(tokens),
            "min": min(tokens) if tokens else None,
            "max": max(tokens) if tokens else None,
        },
        "placement": json_safe_gemma(placement),
        "metric_definitions": {
            "overall_tps": "sum(generated_tokens) / sum(inference_seconds)",
            "mean_sample_tps": "mean(generated_tokens / inference_seconds per MBPP sample)",
            "placement": "TIDE expert cache placement and offload counters for Diffusion-Gemma.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/jingyu/diffusiongemma-int8-vllm/model")
    parser.add_argument("--output-dir", default="/data/jingyu/dInfer/gemma_output")
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--gen-len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--block-length", type=int, default=32)
    parser.add_argument("--tau", type=int, default=6)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--cache-implementation", default="static")
    parser.add_argument("--sampler-entropy-bound", type=float, default=0.1)
    parser.add_argument("--confidence-threshold", type=float, default=None)
    parser.add_argument("--stability-threshold", type=int, default=1)
    parser.add_argument("--expert-cache-cap", type=int, default=32)
    parser.add_argument("--expert-devices", default=None)
    parser.add_argument("--device-map", default="")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    docs = read_local_mbpp_docs_gemma(args.num_samples)
    tokenizer = load_diffusion_gemma_tokenizer_gemma(args.model)
    config = AutoConfig.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )

    model_kwargs = {
        "config": config,
        "torch_dtype": torch.bfloat16,
        "local_files_only": True,
    }
    if args.device_map:
        model_kwargs["low_cpu_mem_usage"] = True
        model_kwargs["device_map"] = args.device_map
    else:
        model_kwargs["low_cpu_mem_usage"] = False
    model = DiffusionGemmaModelLMGemma.from_pretrained(args.model, **model_kwargs).eval()
    if args.device is not None:
        model = model.to(args.device)

    effective_threshold = args.confidence_threshold
    if effective_threshold is None:
        effective_threshold = args.threshold

    placement = model.enable_predictive_expert_offload(
        max_gpu_experts_per_layer=args.expert_cache_cap,
        collect_stats=True,
        tau=args.tau,
        block_length=args.block_length,
        threshold=effective_threshold,
        expert_devices=args.expert_devices,
    )
    model.enable_tide_acceleration_gemma(
        max_denoising_steps=args.steps,
        sampler_entropy_bound=args.sampler_entropy_bound,
        confidence_threshold=effective_threshold,
        threshold=effective_threshold,
        stability_threshold=args.stability_threshold,
        cache_implementation=args.cache_implementation,
        block_length=args.block_length,
        tau=args.tau,
        collect_stats=True,
    )
    placement = dict(model._dinfer_tide_config_gemma)

    rows = []
    samples_path = output_dir / "samples_mbpp5_diffusion_gemma_gemma.jsonl"
    with samples_path.open("w", encoding="utf-8") as handle:
        for index, doc in enumerate(docs):
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": build_prompt_gemma(doc)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            input_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"].to(model.device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            started = time.perf_counter()
            generated, steps = model.generate(
                input_ids=input_ids,
                gen_length=args.gen_len,
                steps=args.steps,
                block_length=args.block_length,
                return_dinfer_stats=True,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            infer_s = time.perf_counter() - started
            generated_tokens = int(generated.numel())
            sample_tps = generated_tokens / infer_s if infer_s else None
            row = {
                "sample_index": index,
                "doc_id": doc.get("_doc_id", index),
                "task_id": doc.get("task_id"),
                "infer_s": infer_s,
                "generated_tokens": generated_tokens,
                "sample_tps": sample_tps,
                "observed_steps": len(steps),
                "step_stats": json_safe_gemma(steps),
                "answer": tokenizer.decode(generated[0], skip_special_tokens=True),
            }
            rows.append(row)
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            print(
                f"{index + 1}/{len(docs)} {row['task_id']} "
                f"tokens={generated_tokens} infer_s={infer_s:.3f} tps={sample_tps:.3f}",
                flush=True,
            )

    summary = summarize_gemma(rows, placement)
    run_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    (output_dir / "run_config_mbpp5_diffusion_gemma_gemma.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary_mbpp5_diffusion_gemma_gemma.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
