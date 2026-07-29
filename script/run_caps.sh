#!/usr/bin/env bash
#
# Run TIDE/dInfer sequentially for one or more GPU expert caps.
# Defaults target inclusionAI/LLaDA2.0-mini and caps 32, 64, and 128.

set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
TIDE_DIR="${ROOT_DIR}/python/dinfer/TIDE"
PYTHON="${PYTHON:-${ROOT_DIR}/.venv/bin/python}"
INCLUDE_PATH="${INCLUDE_PATH:-${ROOT_DIR}/evaluations/tasks}"
MODEL_PATH="${MODEL_PATH:-/research/data/transfer/data/yiren/llada-moe/.hf_cache/hub/models--inclusionAI--LLaDA2.0-mini/snapshots/dad945cac317da394b390f82c7b40691d8a881ed}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/jingyu/new_output}"
GPU="${GPU:-0}"
CAPS="${CAPS:-32 64 128}"
TASKS="${TASKS:-humaneval}"
GEN_LENGTH="${GEN_LENGTH:-256}"
BLOCK_LENGTH="${BLOCK_LENGTH:-32}"
TAU="${TAU:-6}"
THRESHOLD="${THRESHOLD:-0.95}"
LIMIT="${LIMIT:-}"
SAMPLES_FILE="${SAMPLES_FILE:-}"
RUN_PREFIX="${RUN_PREFIX:-tide_llada2_mini}"

usage() {
  cat <<'EOF'
Usage: run_caps.sh [options]

Options:
  --caps "32 64 128"       Expert caps (default: 32 64 128)
  --tasks "humaneval ..."  lm-eval task names (default: humaneval)
  --model PATH              Model path (default: LLaDA2.0-mini snapshot)
  --output-root DIR         Parent output directory
  --gpu ID                  Physical GPU id (default: 0)
  --gen-length N            Maximum generation length (default: 256)
  --block-length N          Diffusion block length (default: 32)
  --tau N                   Jump steps (default: 6)
  --threshold FLOAT         Decoding threshold (default: 0.95)
  --limit N                 Optional lm-eval limit for every task
  --samples FILE            Optional task -> sample-index JSON
  --run-prefix NAME         Output directory prefix
  -h, --help                Show this message

The same settings may be supplied as environment variables shown in the script.
EOF
}

while (($#)); do
  case "$1" in
    --caps) CAPS="$2"; shift 2 ;;
    --tasks) TASKS="$2"; shift 2 ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --gen-length) GEN_LENGTH="$2"; shift 2 ;;
    --block-length) BLOCK_LENGTH="$2"; shift 2 ;;
    --tau) TAU="$2"; shift 2 ;;
    --threshold) THRESHOLD="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --samples) SAMPLES_FILE="$2"; shift 2 ;;
    --run-prefix) RUN_PREFIX="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

read -r -a cap_list <<< "${CAPS}"
read -r -a task_list <<< "${TASKS}"
if ((${#cap_list[@]} == 0 || ${#task_list[@]} == 0)); then
  printf 'CAPS and TASKS must not be empty\n' >&2
  exit 2
fi
for cap in "${cap_list[@]}"; do
  case "${cap}" in 32|64|128) ;; *) printf 'Unsupported cap: %s (use 32, 64, or 128)\n' "${cap}" >&2; exit 2 ;; esac
done
for required in "${PYTHON}" "${MODEL_PATH}" "${TIDE_DIR}/eval_dinfer.py"; do
  if [[ ! -e "${required}" ]]; then
    printf 'Required path not found: %s\n' "${required}" >&2
    exit 2
  fi
done
if [[ -n "${SAMPLES_FILE}" && ! -f "${SAMPLES_FILE}" ]]; then
  printf 'Samples file not found: %s\n' "${SAMPLES_FILE}" >&2
  exit 2
fi

caps_tag="$(IFS=-; printf '%s' "${cap_list[*]}")"
tasks_tag="$(IFS=-; printf '%s' "${task_list[*]}")"
stamp="$(date +%Y%m%d_%H%M%S)"
run_name="${RUN_PREFIX}_${tasks_tag}_caps${caps_tag}_gen${GEN_LENGTH}_tau${TAU}_block${BLOCK_LENGTH}_gpu${GPU}_${stamp}"
base_out="${OUTPUT_ROOT}/${run_name}"
mkdir -p "${base_out}"

{
  printf 'model_path=%s\n' "${MODEL_PATH}"
  printf 'model_type=llada2\n'
  printf 'tasks=%s\n' "${TASKS}"
  printf 'caps=%s\n' "${CAPS}"
  printf 'gen_length=%s\nblock_length=%s\ntau=%s\nthreshold=%s\n' \
    "${GEN_LENGTH}" "${BLOCK_LENGTH}" "${TAU}" "${THRESHOLD}"
  printf 'gpu=%s\nlimit=%s\nsamples_file=%s\nbase_out=%s\n' \
    "${GPU}" "${LIMIT}" "${SAMPLES_FILE}" "${base_out}"
} > "${base_out}/run_config.txt"
printf '%s\n' "${base_out}" > "${base_out}/base_out.txt"

export CUDA_VISIBLE_DEVICES="${GPU}"
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=1
export TRANSFORMERS_TRUST_REMOTE_CODE=1
export TOKENIZERS_PARALLELISM=false
unset OMP_NUM_THREADS MKL_NUM_THREADS
if [[ -f /data/jingyu/gpu_env.sh ]]; then
  # shellcheck source=/dev/null
  source /data/jingyu/gpu_env.sh
  require_cuda_devices 1 "${PYTHON}"
fi

overall_rc=0
for cap in "${cap_list[@]}"; do
  cap_out="${base_out}/cap${cap}_gen${GEN_LENGTH}"
  mkdir -p "${cap_out}/logs" "${cap_out}/tasks"
  for task in "${task_list[@]}"; do
    task_out="${cap_out}/tasks/${task}"
    mkdir -p "${task_out}"
    extra_args=()
    [[ -n "${LIMIT}" ]] && extra_args+=(--limit "${LIMIT}")
    [[ -n "${SAMPLES_FILE}" ]] && extra_args+=(--samples "${SAMPLES_FILE}")
    printf '%s START cap=%s task=%s\n' "$(date -Is)" "${cap}" "${task}" | tee -a "${base_out}/status.log"
    (
      cd "${TIDE_DIR}"
      "${PYTHON}" eval_dinfer.py \
        --tasks "${task}" \
        "${extra_args[@]}" \
        --confirm_run_unsafe_code \
        --model dInfer_eval \
        --model_args "model_path=${MODEL_PATH},model_type=llada2,gen_length=${GEN_LENGTH},block_length=${BLOCK_LENGTH},threshold=${THRESHOLD},show_speed=True,save_dir=${task_out},save_samples=True,eos_early_stop=False,collect_stats=True,max_gpu_experts_per_layer=${cap},jump_steps=${TAU},do_sample=False" \
        --output_path "${task_out}" \
        --include_path "${INCLUDE_PATH}" \
        --apply_chat_template \
        --log_samples
    ) > "${cap_out}/logs/${task}.log" 2>&1
    rc=$?
    printf '%s END cap=%s task=%s rc=%s\n' "$(date -Is)" "${cap}" "${task}" "${rc}" | tee -a "${base_out}/status.log"
    [[ "${rc}" == 0 ]] || overall_rc="${rc}"
  done
done

printf '%s START summarize\n' "$(date -Is)" | tee -a "${base_out}/status.log"
"${PYTHON}" "${SCRIPT_DIR}/summarize_tide_metrics.py" "${base_out}" > "${base_out}/summarize.log" 2>&1
summary_rc=$?
[[ "${summary_rc}" == 0 ]] || overall_rc="${summary_rc}"
printf '%s DONE summarize_rc=%s overall_rc=%s output=%s\n' \
  "$(date -Is)" "${summary_rc}" "${overall_rc}" "${base_out}" | tee -a "${base_out}/status.log"
exit "${overall_rc}"
