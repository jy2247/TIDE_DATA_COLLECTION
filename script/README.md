# LLaDA 2.0 Mini TIDE scripts

This directory contains the run, data-generation, and statistics tools that use
one compatible output layout. The default model is the local
`inclusionAI/LLaDA2.0-mini` snapshot and the default expert caps are
`32 64 128`.

## Install the environment

```bash
cd /data/jingyu/dInfer
./script/setup_env.sh
```

The installer creates `.venv` inside this repository and installs the pinned
TIDE dependencies, vLLM, and dInfer. It can be run repeatedly to update an
existing environment. To rebuild it from scratch:

```bash
./script/setup_env.sh --recreate
```

Installation needs internet access unless the required packages are already in
the local pip cache. The model weights and Hugging Face datasets are separate
from the Python environment.

## Run

```bash
cd /data/jingyu/dInfer
./script/run_caps.sh
```

This runs the complete HumanEval task sequentially on GPU 0. Common examples:

```bash
# A one-sample smoke test for every cap
./script/run_caps.sh --limit 1

# Selected caps and tasks
./script/run_caps.sh \
  --caps "32 64 128" \
  --tasks "gsm8k_llada_mini mbpp_sanitized_llada_mini" \
  --gen-length 256 \
  --gpu 0

# Override the model or output location
MODEL_PATH=/path/to/LLaDA2.0-mini \
OUTPUT_ROOT=/path/to/output \
./script/run_caps.sh
```

Output layout:

```text
<run>/
  run_config.txt
  status.log
  cap32_gen256/tasks/<task>/
  cap64_gen256/tasks/<task>/
  cap128_gen256/tasks/<task>/
  tide_metrics_summary.json
  tide_metrics_summary.csv
```

## Generate a fixed sample set

The generator creates both a full JSONL manifest and the task-to-index JSON file
accepted by `run_caps.sh --samples`:

```bash
./.venv/bin/python script/generate_sample_manifest.py
./script/run_caps.sh \
  --tasks "mbpp_sanitized_llada_mini gsm8k_llada_mini hendrycks_math500 humaneval ifeval" \
  --samples /data/jingyu/new_output/tide_fixed_samples/llada2_mini_5tasks_100each.indices.json
```

Dataset downloads require network access. Use `--samples-per-task` and `--tasks`
to select a smaller or different fixed set.

## Rebuild statistics

```bash
./.venv/bin/python script/summarize_tide_metrics.py /path/to/run
```

For HumanEval correctness (this executes generated code in subprocesses):

```bash
HF_ALLOW_CODE_EVAL=1 \
./.venv/bin/python script/validate_humaneval.py /path/to/run
```

All scripts accept `--help`. Older scripts outside this directory are preserved
and remain usable.
