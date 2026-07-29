#!/usr/bin/env python3
"""Create a reproducible task/sample-index manifest for run_caps.sh."""

import argparse
import json
from pathlib import Path

from datasets import load_dataset


DATASETS = {
    "mbpp_sanitized_llada_moe": ("json", None, "train", {
        "data_files": "https://huggingface.co/datasets/Muennighoff/mbpp/resolve/main/data/sanitized-mbpp.json"
    }),
    "mbpp_sanitized_llada_mini": ("json", None, "train", {
        "data_files": "https://huggingface.co/datasets/Muennighoff/mbpp/resolve/main/data/sanitized-mbpp.json"
    }),
    "gsm8k_llada_moe": ("openai/gsm8k", "main", "test", {}),
    "gsm8k_llada_mini": ("openai/gsm8k", "main", "test", {}),
    "hendrycks_math500": ("HuggingFaceH4/MATH-500", None, "test", {}),
    "humaneval": ("openai/openai_humaneval", None, "test", {}),
    "ifeval": ("google/IFEval", None, "train", {}),
}
DEFAULT_TASKS = [
    "mbpp_sanitized_llada_mini",
    "gsm8k_llada_mini",
    "hendrycks_math500",
    "humaneval",
    "ifeval",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("/data/jingyu/new_output/tide_fixed_samples"))
    parser.add_argument("--samples-per-task", type=int, default=100)
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS, choices=sorted(DATASETS))
    args = parser.parse_args()
    if args.samples_per_task < 1:
        parser.error("--samples-per-task must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"llada2_mini_{len(args.tasks)}tasks_{args.samples_per_task}each"
    jsonl_path = args.output_dir / f"{stem}.jsonl"
    indices_path = args.output_dir / f"{stem}.indices.json"
    counts = {}
    indices = {}
    global_index = 0

    with jsonl_path.open("w", encoding="utf-8") as output:
        for task in args.tasks:
            path, name, split, kwargs = DATASETS[task]
            dataset = load_dataset(path, name, split=split, **kwargs)
            if len(dataset) < args.samples_per_task:
                raise RuntimeError(f"{task} has only {len(dataset)} samples")
            indices[task] = list(range(args.samples_per_task))
            for local_index, doc in enumerate(dataset.select(indices[task])):
                row = {
                    "task": task,
                    "local_index": local_index,
                    "global_index": global_index,
                    "doc_id": local_index,
                    "split": split,
                    "doc": dict(doc),
                }
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                global_index += 1
            counts[task] = args.samples_per_task

    indices_path.write_text(json.dumps(indices, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "manifest": str(jsonl_path),
        "samples_file": str(indices_path),
        "total": global_index,
        "counts": counts,
    }
    summary_path = args.output_dir / f"{stem}.summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
