#!/usr/bin/env python3
"""Summarize TIDE JSONL metrics across cap/task output directories."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def flatten(value, prefix=""):
    result = {}
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"offload_info", "threadpool_info"}:
                continue
            result.update(flatten(child, f"{prefix}.{key}" if prefix else str(key)))
    elif numeric(value):
        result[prefix] = float(value)
    return result


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    base = args.output_dir.resolve()
    rank_paths = sorted(base.glob("cap*_gen*/tasks/*/rank_0.jsonl"))
    if not rank_paths:
        # Compatibility with the older HumanEval cap layout.
        rank_paths = sorted(base.glob("cap*_gen*/rank_0.jsonl"))
    if not rank_paths:
        rank_paths = sorted(base.glob("tasks/*/rank_0.jsonl"))
    if not rank_paths:
        raise SystemExit(f"no rank_0.jsonl files found below {base}")

    detailed = {}
    rows = []
    for rank_path in rank_paths:
        relative = rank_path.relative_to(base)
        cap = relative.parts[0] if relative.parts[0].startswith("cap") else "unspecified"
        task = "humaneval" if rank_path.parent.name.startswith("cap") else rank_path.parent.name
        sums, counts = defaultdict(float), defaultdict(int)
        sample_count = 0
        with rank_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                sample_count += 1
                for key, value in flatten(json.loads(line)).items():
                    sums[key] += value
                    counts[key] += 1
        means = {key: sums[key] / counts[key] for key in sorted(sums)}
        tide_path = rank_path.parent / "tide_metrics.json"
        tide = json.loads(tide_path.read_text(encoding="utf-8")) if tide_path.exists() else {}
        key = f"{cap}/{task}"
        detailed[key] = {
            "cap": cap,
            "task": task,
            "rank_0_jsonl": str(rank_path),
            "samples": sample_count,
            "sample_mean_metrics": means,
            "tide_metrics_aggregate": {k: v for k, v in tide.items() if numeric(v)},
        }
        rows.append({
            "cap": cap,
            "task": task,
            "samples": sample_count,
            "avg_generated_tokens": means.get("token_number"),
            "avg_sample_time_s": means.get("sample_time_s"),
            "mean_sample_tps": means.get("tokens_per_second"),
            "overall_tps": tide.get("throughput_tokens_per_s"),
            "avg_step_count": means.get("step_count"),
            "avg_step_latency_ms": means.get("metrics.avg_step_latency_ms"),
            "miss_rate": means.get("metrics.miss_rate"),
            "hit_rate": means.get("metrics.hit_rate"),
            "avg_cpu_compute_time_s": means.get("metrics.cpu_compute_time_s"),
            "avg_gpu_compute_time_s": means.get("metrics.gpu_compute_time_s"),
            "avg_migration_time_s": means.get("metrics.migration_total_time_s"),
        })

    json_path = base / "tide_metrics_summary.json"
    csv_path = base / "tide_metrics_summary.csv"
    json_path.write_text(json.dumps(detailed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(csv_path, rows, list(rows[0]))
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()
