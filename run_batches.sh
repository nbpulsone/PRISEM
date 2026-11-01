#!/bin/bash
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=64g
#SBATCH -p short
#SBATCH -t 24:00:00
#SBATCH --gres=gpu:1
#SBATCH -C "A100|V100|P100|A30|A100-80G"
#SBATCH --array=0-39

#SBATCH -o ./logs/prisem_%A_%a.out
#SBATCH -e ./logs/prisem_%A_%a.err

set -euo pipefail

script_dir="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
cd "$script_dir"

batch_sizes=(1 8 16 32 64 128 256 512 1024 2048)
datasets=(wdc_all_small wdc_all_medium wdc_all_large wdc_all_xlarge)
run_prisem="$script_dir/run_prisem.sh"
if [[ ! -f "$run_prisem" ]]; then
  echo "ERROR: cannot find run_prisem.sh at '$run_prisem'. Submit from the repository root." >&2
  exit 1
fi

run_batch() {
  local dataset="$1"
  local batch_size="$2"
  local run_id="$3"
  local output="allocation_uniform_10000_${dataset}_batch_${batch_size}_run_${run_id}.jsonl"

  echo "======== Running ${run_id}: dataset ${dataset}, LLM batch size ${batch_size} ========"
  bash "$run_prisem" "$dataset" 10000 uniform Qwen/Qwen3.5-9B distilbert "$batch_size" "$output"
}

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  task_id="$SLURM_ARRAY_TASK_ID"
  total_tasks=$((${#batch_sizes[@]} * ${#datasets[@]}))
  if [[ ! "$task_id" =~ ^[0-9]+$ ]] || (( task_id >= total_tasks )); then
    echo "ERROR: invalid array task id '$task_id'; expected 0-$(( total_tasks - 1 ))." >&2
    exit 1
  fi

  batch_index=$((task_id / ${#datasets[@]}))
  dataset_index=$((task_id % ${#datasets[@]}))
  run_batch "${datasets[$dataset_index]}" "${batch_sizes[$batch_index]}" "$task_id"
else
  total_tasks=$((${#batch_sizes[@]} * ${#datasets[@]}))
  for ((task_id = 0; task_id < total_tasks; task_id++)); do
    batch_index=$((task_id / ${#datasets[@]}))
    dataset_index=$((task_id % ${#datasets[@]}))
    run_batch "${datasets[$dataset_index]}" "${batch_sizes[$batch_index]}" "$task_id"
  done
fi
