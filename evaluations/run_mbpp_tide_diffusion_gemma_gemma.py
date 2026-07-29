#!/usr/bin/env python3
"""
Single-sample MBPP smoke run for Diffusion-Gemma through dInfer's Gemma adapter.

Run with the Diffusion-Gemma environment:

    PYTHONPATH=/data/jingyu/dInfer/python \
      /data/jingyu/diffusiongemma-int8-vllm/.venv/bin/python \
      /data/jingyu/dInfer/evaluations/run_mbpp_tide_diffusion_gemma_gemma.py \
      --model /data/jingyu/diffusiongemma-int8-vllm/model \
      --output-dir /data/jingyu/new_output/dinfer_diffusiongemma_tide_smoke
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoConfig

from dinfer.model.modeling_diffusion_gemma_gemma import (
    DiffusionGemmaModelLMGemma,
    load_diffusion_gemma_tokenizer_gemma,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/jingyu/diffusiongemma-int8-vllm/model")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gen-len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--block-length", type=int, default=32)
    parser.add_argument("--tau", type=int, default=6)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--cache-implementation", default="static")
    parser.add_argument("--sampler-entropy-bound", type=float, default=0.1)
    parser.add_argument("--confidence-threshold", type=float, default=None)
    parser.add_argument("--stability-threshold", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(
        "json",
        data_files=(
            "https://huggingface.co/datasets/Muennighoff/mbpp/resolve/main/"
            "data/sanitized-mbpp.json"
        ),
        split="train",
    )
    doc = dict(dataset[args.sample_index])
    tests = "\n".join(doc["test_list"])
    user_prompt = (
        f"You are an expert Python programmer, and here is your task: {doc['prompt']} "
        f"Your code should pass these tests:\n\n{tests}\n\n"
        "Please enclose your code within delimiters as follows:\n"
        "```python\n# YOUR CODE HERE\n```\n"
    )

    tokenizer = load_diffusion_gemma_tokenizer_gemma(args.model)
    messages = [{"role": "user", "content": user_prompt}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]

    config = AutoConfig.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    model = DiffusionGemmaModelLMGemma.from_pretrained(
        args.model,
        config=config,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval()
    if args.device != "auto":
        model = model.to(args.device)

    effective_threshold = args.confidence_threshold
    if effective_threshold is None:
        effective_threshold = args.threshold

    placement = model.enable_tide_acceleration_gemma(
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
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    started = time.perf_counter()
    generated, steps = model.generate(
        input_ids=input_ids.to(model.device),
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
    answer = tokenizer.decode(generated[0], skip_special_tokens=True)
    metrics = {
        "task": "mbpp_sanitized_diffusion_gemma",
        "sample_index": args.sample_index,
        "samples": 1,
        "gen_len": args.gen_len,
        "configured_steps": args.steps,
        "avg_tokens": generated_tokens,
        "avg_infer_s": infer_s,
        "mean_sample_tps": sample_tps,
        "overall_tps": sample_tps,
        "observed_steps": len(steps),
        "moe_layers": len(model.moe_layers),
        "placement": placement,
        "metric_definitions": {
            "overall_tps": "generated_tokens / inference_seconds",
            "placement": "TIDE-compatible control surface; Diffusion-Gemma uses native fused expert tensors.",
        },
    }
    record = {"doc": doc, "prompt": prompt, "answer": answer, "metrics": metrics}
    (output_dir / "rank_0_diffusion_gemma_gemma.jsonl").write_text(
        json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "tide_metrics_diffusion_gemma_gemma.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
