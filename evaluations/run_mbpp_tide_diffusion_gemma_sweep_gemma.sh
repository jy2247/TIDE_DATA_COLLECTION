#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/jingyu"
DINFER="$ROOT/dInfer"
MODEL="$ROOT/diffusiongemma-int8-vllm/model"
PY="$ROOT/diffusiongemma-int8-vllm/.venv/bin/python"
OUT="${OUT:-$DINFER/gemma_output}"
GPU_SET="${GPU_SET:-2,3}"
EXPERT_DEVICES="${EXPERT_DEVICES:-0+1}"
SAMPLES="${SAMPLES:-5}"
STEPS="${STEPS:-32}"
BLOCK_LENGTH="${BLOCK_LENGTH:-32}"
TAU="${TAU:-6}"
THRESHOLD="${THRESHOLD:-0.95}"

source "$ROOT/gpu_env.sh"
CUDA_VISIBLE_DEVICES="$GPU_SET" require_cuda_devices 2 "$PY"

for cap in 32 64; do
  for gen_len in 256 1024; do
    run_dir="$OUT/cap${cap}_gen${gen_len}"
    mkdir -p "$run_dir"
    CUDA_VISIBLE_DEVICES="$GPU_SET" PYTHONPATH="$DINFER/python" "$PY" \
      "$DINFER/evaluations/run_mbpp5_tide_diffusion_gemma_gemma.py" \
      --model "$MODEL" \
      --output-dir "$run_dir" \
      --num-samples "$SAMPLES" \
      --gen-len "$gen_len" \
      --steps "$STEPS" \
      --block-length "$BLOCK_LENGTH" \
      --tau "$TAU" \
      --threshold "$THRESHOLD" \
      --expert-cache-cap "$cap" \
      --expert-devices "$EXPERT_DEVICES"
  done
done
