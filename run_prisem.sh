#!/bin/bash
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=64g
#SBATCH -p short
#SBATCH -t 24:00:00
#SBATCH --gres=gpu:1
#SBATCH -C "A100|V100|P100|A30|A100-80G"

#SBATCH -o ./logs/prisem_%j.out
#SBATCH -e ./logs/prisem_%j.err

set -euo pipefail

if ! command -v module >/dev/null 2>&1 && [[ -r /etc/profile ]]; then
  set +u
  source /etc/profile
  set -u
fi

module purge
module load cuda/12.8.0/4fdo42o
module load python/3.11.12/7vjddo3
source ./prisem_env/bin/activate

mkdir -p logs
export PYTHONUNBUFFERED=1

# Load Hugging Face token for Jellyfish / Hugging Face model access.
if [[ -z "${HUGGINGFACE_HUB_TOKEN:-}" ]]; then
  if [[ -f "$HOME/.hf" ]]; then
    export HUGGINGFACE_HUB_TOKEN="$(cat "$HOME/.hf")"
  else
    echo "ERROR: HUGGINGFACE_HUB_TOKEN not set and $HOME/.hf not found." >&2
    exit 1
  fi
fi

# gather the user defined parameters
dataset="${1:-wdc_all_medium}"
budget="${2:-10000}"
alloc="${3:-confidence}" # available allocations: uniform, conservative, greedy, and confidence
llm="${4:-NECOUDBFM/Jellyfish-8B}"
plm="${5:-distilbert}" # distilbert, roberta
llm_batch_size="${6:-8}"
output="${7:-allocation_${alloc}_${budget}.jsonl}"

# run the train and evaluation script
echo "======== Running $alloc allocation ========"
echo "llm model: $llm"
python train_eval_prisem.py \
  --task "$dataset" \
  --budget "$budget" \
  --allocation "$alloc" \
  --n_epochs 5 \
  --methods sim,llm \
  --costs sim:0,llm:1 \
  --save_model \
  --lm "$plm" \
  --hf_model "$llm" \
  --hf_4bit \
  --shuffle_inference \
  --output "$output" \
  --llm_batch_size "$llm_batch_size"
echo "======== $alloc allocation completed ========"
