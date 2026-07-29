#!/usr/bin/env python3
"""Validate saved HumanEval generations for cap 32/64/128 without loading a model."""

import argparse
import importlib.util
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def find_task_dir(base, cap, gen_length):
    candidates = [
        base / f"cap{cap}_gen{gen_length}" / "tasks" / "humaneval",
        base / f"cap{cap}_gen{gen_length}",
    ]
    for candidate in candidates:
        if (candidate / "rank_0.jsonl").exists():
            return candidate
    raise FileNotFoundError(f"HumanEval rank_0.jsonl not found for cap {cap}")


def load_checker(execute_py):
    spec = importlib.util.spec_from_file_location("humaneval_execute", execute_py)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.check_correctness


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--caps", type=int, nargs="+", default=[32, 64, 128], choices=[32, 64, 128])
    parser.add_argument("--gen-length", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument(
        "--execute-py",
        type=Path,
        help="Path to Hugging Face code_eval execute.py (auto-detected when omitted)",
    )
    args = parser.parse_args()

    execute_py = args.execute_py
    if execute_py is None:
        matches = sorted(
            Path.home().glob(".cache/huggingface/modules/evaluate_modules/metrics/"
                             "evaluate-metric--code_eval/*/execute.py")
        )
        if not matches:
            raise SystemExit("code_eval execute.py not found; pass --execute-py")
        execute_py = matches[-1]
    checker = load_checker(execute_py)

    task_dirs = {cap: find_task_dir(args.output_dir, cap, args.gen_length) for cap in args.caps}
    sample_logs = sorted(task_dirs[args.caps[0]].glob("*/samples_humaneval_*.jsonl"))
    if not sample_logs:
        sample_logs = sorted(task_dirs[args.caps[0]].glob("samples_humaneval_*.jsonl"))
    if not sample_logs:
        raise SystemExit("reference samples_humaneval_*.jsonl not found")
    docs = {row["doc_id"]: row["doc"] for row in read_jsonl(sample_logs[-1])}

    summary = {}
    for cap, task_dir in task_dirs.items():
        rows = read_jsonl(task_dir / "rank_0.jsonl")
        by_id = {row["doc_id"]: row for row in rows}
        if set(by_id) != set(docs):
            raise SystemExit(f"cap {cap}: generated and reference doc IDs differ")
        results = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for doc_id, doc in docs.items():
                candidate = doc["prompt"] + by_id[doc_id]["generated_text"]
                tests = doc["test"] + "\ncheck(" + doc["entry_point"] + ")"
                future = pool.submit(checker, candidate + "\n" + tests, args.timeout, doc_id, 0)
                futures[future] = doc_id
            for future in as_completed(futures):
                result = future.result()
                results[result["task_id"]] = result
        ordered = [results[key] for key in sorted(results)]
        passed = sum(bool(row["passed"]) for row in ordered)
        report = {
            "cap": cap,
            "total": len(ordered),
            "passed": passed,
            "pass@1": passed / len(ordered),
            "result_counts": dict(Counter(row["result"] for row in ordered)),
            "details": ordered,
        }
        (task_dir / "humaneval_validation.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        summary[str(cap)] = {key: report[key] for key in ("total", "passed", "pass@1")}
        print(f"cap {cap}: {passed}/{len(ordered)} ({report['pass@1']:.6f})", flush=True)

    path = args.output_dir / "humaneval_accuracy_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
