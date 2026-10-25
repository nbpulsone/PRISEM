#!/bin/bash
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=64g
#SBATCH -p short
#SBATCH -t 24:00:00
#SBATCH --gres=gpu:1
#SBATCH -C "A100|V100|P100|A30|A100-80G"
#SBATCH --array=0-43

#SBATCH -o ./logs/prisem_%A_%a.out
#SBATCH -e ./logs/prisem_%A_%a.err

set -euo pipefail

script_dir="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "$script_dir"

batch_sizes=(1 1 1 1 8 8 8 8 16 16 16 16 32 32 32 32 64 64 64 64 128 128 128 128 256 256 256 256 512 512 512 512 1024 1024 1024 1024 2048 2048 2048 2048 4096 4096 4096 4096)
run_prisem="$script_dir/run_prisem.sh"
if [[ ! -f "$run_prisem" ]]; then
  echo "ERROR: cannot find run_prisem.sh at '$run_prisem'. Submit from the repository root." >&2
  exit 1
fi

run_batch() {
  local batch_size="$1"
  local run_id="$2"
  local output="allocation_uniform_300_batch_${batch_size}_run_${run_id}.jsonl"

  echo "======== Running ${run_id}: LLM batch size ${batch_size} ========"
  bash "$run_prisem" wdc_all_medium 10000 uniform Qwen/Qwen3.5-9B distilbert "$batch_size" "$output"
}

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  task_id="$SLURM_ARRAY_TASK_ID"
  if [[ ! "$task_id" =~ ^[0-9]+$ ]] || (( task_id >= ${#batch_sizes[@]} )); then
    echo "ERROR: invalid array task id '$task_id'; expected 0-$(( ${#batch_sizes[@]} - 1 ))." >&2
    exit 1
  fi

  run_batch "${batch_sizes[$task_id]}" "$task_id"
else
  for task_id in "${!batch_sizes[@]}"; do
    run_batch "${batch_sizes[$task_id]}" "$task_id"
  done
fi