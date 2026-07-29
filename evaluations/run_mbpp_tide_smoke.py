import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoTokenizer

from dinfer.model.modeling_llada2_moe import LLaDA2MoeModelLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cap", type=int, default=64)
    parser.add_argument("--gen-len", type=int, default=1024)
    parser.add_argument("--block-length", type=int, default=32)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--tau", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument(
        "--expert-devices",
        default=None,
        help="CUDA device IDs that jointly hold resident experts, e.g. 0+1",
    )
    parser.add_argument(
        "--require-full-cap",
        action="store_true",
        help="fail instead of silently lowering cap when visible GPUs lack memory",
    )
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

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    messages = [{"role": "user", "content": user_prompt}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]

    config = AutoConfig.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    model = LLaDA2MoeModelLM.from_pretrained(
        args.model,
        config=config,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval()
    placement = model.enable_predictive_expert_offload(
        max_gpu_experts_per_layer=args.cap,
        collect_stats=True,
        jump_steps=args.tau,
        expert_devices=args.expert_devices,
    )
    if args.require_full_cap and placement["gpu_expert_budget_per_layer"] < args.cap:
        raise RuntimeError(
            f"requested cap={args.cap}, but available VRAM only fits "
            f"cap={placement['gpu_expert_budget_per_layer']}: {placement['memory_by_device']}"
        )
    torch.cuda.synchronize()

    started = time.perf_counter()
    generated, steps = model.generate(
        input_ids=input_ids,
        gen_length=args.gen_len,
        block_length=args.block_length,
        steps=args.steps,
        threshold=args.threshold,
        temperature=0.0,
        eos_early_stop=True,
        do_sample=False,
    )
    torch.cuda.synchronize()
    infer_s = time.perf_counter() - started

    generated_tokens = int(generated.numel())
    sample_tps = generated_tokens / infer_s
    step_count = len(steps)
    step_ms = [float(row["elapsed_ms"]) for row in steps]

    cpu_calls = gpu_calls = migration_s = cpu_compute_s = 0.0
    cpu_layer_steps = migration_layer_steps = 0
    for row in steps:
        for layer_stats in row["offload_stats_by_layer"].values():
            c_calls = int(layer_stats["cpu_calls"])
            g_calls = int(layer_stats["gpu_calls"])
            promotions = int(layer_stats["promotions"])
            cpu_calls += c_calls
            gpu_calls += g_calls
            cpu_compute_s += float(layer_stats["cpu_compute_time"])
            migration_s += float(layer_stats["experts_move_time"])
            cpu_layer_steps += int(c_calls > 0)
            migration_layer_steps += int(promotions > 0)

    layer_step_denominator = max(1, step_count * len(model.moe_layers))
    call_denominator = max(1.0, cpu_calls + gpu_calls)
    metrics = {
        "task": "mbpp_sanitized_llada_mini",
        "sample_index": args.sample_index,
        "samples": 1,
        "cap": args.cap,
        "gen_len": args.gen_len,
        "block_length": args.block_length,
        "configured_steps_per_block": args.steps,
        "tau": args.tau,
        "threshold": args.threshold,
        "avg_tokens": generated_tokens,
        "avg_infer_s": infer_s,
        "mean_sample_tps": sample_tps,
        "overall_tps": sample_tps,
        "avg_step_ms": sum(step_ms) / max(1, step_count),
        "miss_rate": cpu_calls / call_denominator,
        "avg_cpu_s": cpu_compute_s,
        "avg_migration_s": migration_s,
        "avg_cpu_layer_steps": cpu_layer_steps / layer_step_denominator,
        "avg_migration_layer_steps": migration_layer_steps / layer_step_denominator,
        "observed_steps": step_count,
        "moe_layers": len(model.moe_layers),
        "placement": placement,
        "metric_definitions": {
            "miss_rate": "CPU expert calls / all expert calls",
            "avg_cpu_s": "summed CPU expert compute time in seconds per sample",
            "avg_cpu_layer_steps": "fraction of MoE layer-steps with CPU expert work",
            "avg_migration_layer_steps": "fraction of MoE layer-steps with promotions",
        },
    }
    answer = tokenizer.decode(generated[0], skip_special_tokens=True)
    record = {"doc": doc, "prompt": prompt, "answer": answer, "metrics": metrics}
    (output_dir / "rank_0.jsonl").write_text(
        json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "tide_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
