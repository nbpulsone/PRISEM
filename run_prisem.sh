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

# run the train and evaluation script
echo "======== Running $alloc allocation ========"
echo "llm model: $llm"
python train_eval_prisem.py \
  --task "$dataset" \
  --budget "$budget" \
  --allocation "$alloc" \
  --n_epochs 5 \
  --methods sim,rf,ditto,llm \
  --costs sim:0,rf:1,ditto:2,llm:3 \
  --llm_batch_size "$llm_batch_size" \
  --save_model \
  --lm "$plm" \
  --hf_model "$llm" \
  --hf_4bit \
  --shuffle_inference \
  --output "allocation_${alloc}_${budget}.jsonl"
echo "======== $alloc allocation completed ========"
