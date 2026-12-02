"""
Unified EM training + allocation inference script.

This file extends the original Ditto train_ditto.py with two additional EM methods:
  1) Traditional RF baseline: a lightweight Magellan-style RandomForest model over
     parsed DITTO records and string-similarity features.
  2) LLM baseline: Jellyfish / HF causal LM zero-shot inference.

Expected DITTO file format:
  <left record>\t<right record>\t<label>
where each record usually looks like:
  COL attr1 VAL value1 COL attr2 VAL value2 ...

Example usage:
  python train_eval_prisem.py \
    --mode all \
    --task wdc_all_medium \
    --budget 10000 \
    --allocation confidence \
    --methods sim,rf,ditto,llm \
    --costs sim:0,rf:1,ditto:2,llm:3 \
    --hf_model NECOUDBFM/Jellyfish-8B \
    --hf_4bit \
    --save_model

Notes:
  - Ditto training uses the original ditto_light.ditto.train(...) call.
  - Ditto inference APIs differ across Ditto checkouts. This script tries several
    common helper APIs. If your local Ditto checkout exposes a different predict
    function, edit `predict_ditto_pairs` only.
  - The RF model is intentionally self-contained so it can run directly on DITTO
    train/test files without requiring Abt-Buy tableA/tableB CSVs.
"""

import argparse
import csv
import json
import math
import os
import random
from typing import Dict
import numpy as np
import torch
import pynvml
import time

from prisem.allocation.knapsack import solve_ukp, solve_cc_mckp, solve_sim_mckp
from prisem.data_utils import read_ditto_file, token_set
import prisem.energy_utils as energy_utils
from prisem.eval_utils import binary_metrics, summarize_method
from prisem.registry import build_matcher_registry

from prisem.matchers.rf import train_rf_model
from prisem.matchers.plm import (
    load_task_config,
    prepare_ditto_files,
    predict_ditto_pairs_with_probs,
    train_ditto_model,
)

from prisem.allocation.static import (
    parse_costs,
    uniform_allocation,
    single_paid_method_allocation,
    slice_by_allocation,
)

from prisem.allocation.confidence import (
    run_confidence_allocation,
)

try:
    import joblib
except Exception:  # pragma: no cover
    joblib = None

def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def write_jsonl(path: str, record: Dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def write_batch_testing_csv(args, result: Dict, energy_report: Dict) -> None:
    llm_results = result.get("by_method", {}).get("llm")
    if llm_results is None:
        return

    path = "batch_testing.csv"
    columns = [
        "llm batch size",
        "llm f1 score",
        "llm average energy per pair",
        "llm sum of inference energy",
        "dataset",
    ]
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if write_header:
            writer.writeheader()
        writer.writerow({
            "llm batch size": args.llm_batch_size,
            "llm f1 score": llm_results["metrics"]["f1"],
            "llm average energy per pair": energy_report[
                "avg llm pair inference energy (J)"
            ],
            "llm sum of inference energy": energy_report[
                "sum llm inferences energy (J)"
            ],
            "dataset": args.task,
        })

# ----------------------------- Validation ------------------------------------
def run_validation(args, config, rf_model):
    methods = [
        method.strip()
        for method in args.methods.split(",")
        if method.strip() and method.strip() != "sim"
    ]
    if not methods:
        return {}, {}, []

    supported_methods = {"rf", "ditto", "llm"}
    unknown_methods = [method for method in methods if method not in supported_methods]
    if unknown_methods:
        raise ValueError(f"Unknown validation matcher(s): {', '.join(unknown_methods)}")

    _, validset, _ = prepare_ditto_files(config, args)
    examples = read_ditto_file(validset)
    validation_examples = examples#[:500]
    matchers = build_matcher_registry(args, config, rf_model)

    original_energy_info = energy_utils.energy_info.copy()
    original_time_info = energy_utils.time_info.copy()
    original_rf_pairs = energy_utils.rf_pairs
    original_plm_batch_size = energy_utils.plm_batch_size
    original_plm_batch_energy = list(energy_utils.plm_batch_inference_energy)
    original_plm_batch_time = list(energy_utils.plm_batch_inference_time)
    original_llm_batch_energy = list(energy_utils.llm_batch_inference_energy)
    original_llm_pair_energy = list(energy_utils.llm_pair_inference_energy)
    original_llm_pair_time = list(energy_utils.llm_pair_inference_time)

    validation_metrics = {}
    validation_energy = {}
    try:
        for method in methods:
            if method not in matchers:
                raise ValueError(f"Unknown validation matcher: {method}")
            method_examples = validation_examples
            if not method_examples:
                predictions = []
                total_energy_j = 0.0
            else:
                plm_energy_start = len(energy_utils.plm_batch_inference_energy)
                llm_energy_start = len(energy_utils.llm_batch_inference_energy)
                if method == "ditto":
                    predictions, _ = predict_ditto_pairs_with_probs(
                        args,
                        method_examples,
                        config,
                        threshold=0.5,
                    )
                else:
                    predictions = matchers[method]["predict"](method_examples)
                if method == "rf":
                    total_energy_j = (
                        energy_utils.energy_info["post_rf_inference"]
                        - energy_utils.energy_info["pre_rf_inference"]
                    ) / 1000
                elif method == "ditto":
                    total_energy_j = sum(
                        energy_utils.plm_batch_inference_energy[plm_energy_start:]
                    ) / 1000
                else:
                    total_energy_j = sum(
                        energy_utils.llm_batch_inference_energy[llm_energy_start:]
                    ) / 1000

            if len(predictions) != len(method_examples):
                raise RuntimeError(
                    f"{method} returned {len(predictions)} validation predictions "
                    f"for {len(method_examples)} examples."
                )
            for example, prediction in zip(method_examples, predictions):
                correct = int(prediction == example.label)
                if method == "rf":
                    example.validation_data.rf_correct = correct
                elif method == "ditto":
                    example.validation_data.plm_correct = correct
                else:
                    example.validation_data.llm_correct = correct

            metrics = binary_metrics(
                [example.label for example in method_examples],
                predictions,
            )
            corner_examples = [example for example in method_examples if example.cc == 1]
            non_corner_examples = [example for example in method_examples if example.cc == 0]

            corner_predictions = [
                prediction
                for example, prediction in zip(method_examples, predictions)
                if example.cc == 1
            ]
            non_corner_predictions = [
                prediction
                for example, prediction in zip(method_examples, predictions)
                if example.cc == 0
            ]
            corner_metrics = binary_metrics(
                [example.label for example in corner_examples],
                corner_predictions,
            )
            non_corner_metrics = binary_metrics(
                [example.label for example in non_corner_examples],
                non_corner_predictions,
            )
            validation_metrics[method] = {
                "n": len(method_examples),
                "f1": metrics["f1"],
                "corner": {
                    "n": len(corner_examples),
                    "f1": corner_metrics["f1"],
                    "metrics": corner_metrics,
                },
                "non_corner": {
                    "n": len(non_corner_examples),
                    "f1": non_corner_metrics["f1"],
                    "metrics": non_corner_metrics,
                },
            }
            energy_model = "plm" if method == "ditto" else method
            average_energy = (
                total_energy_j / len(method_examples) if method_examples else 0.0
            )
            validation_energy[energy_model] = {
                "total_energy_j": total_energy_j,
                "avg_energy_per_pair_j": average_energy,
                "corner": {
                    "n": len(corner_examples),
                    "total_energy_j": average_energy * len(corner_examples),
                    "avg_energy_per_pair_j": average_energy,
                },
                "non_corner": {
                    "n": len(non_corner_examples),
                    "total_energy_j": average_energy * len(non_corner_examples),
                    "avg_energy_per_pair_j": average_energy,
                },
            }
    finally:
        energy_utils.energy_info.update(original_energy_info)
        energy_utils.time_info.update(original_time_info)
        energy_utils.rf_pairs = original_rf_pairs
        energy_utils.plm_batch_size = original_plm_batch_size
        energy_utils.plm_batch_inference_energy[:] = original_plm_batch_energy
        energy_utils.plm_batch_inference_time[:] = original_plm_batch_time
        energy_utils.llm_batch_inference_energy[:] = original_llm_batch_energy
        energy_utils.llm_pair_inference_energy[:] = original_llm_pair_energy
        energy_utils.llm_pair_inference_time[:] = original_llm_pair_time

    return validation_metrics, validation_energy, validation_examples


# ----------------------------- Allocation ------------------------------------
def run_alloc_inference(args, config, run_tag, rf_model, alloc='uniform', validation_metrics=None, validation_energy=None, validation_pairs=None) -> Dict:
    # extract methods and costs
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    costs = parse_costs(args.costs)
    if "sim" not in methods: # fallback: use 0-cost simple similarity calculation
        methods.append("sim")
    matchers = build_matcher_registry(args, config, rf_model)

    # extract testset for inference from ditto-formated data
    _, _, testset = prepare_ditto_files(config, args)
    examples = read_ditto_file(testset, limit=args.limit)
    if args.shuffle_inference:
        rng = random.Random(args.run_id)
        rng.shuffle(examples)

    if alloc == 'ukp':
        validation_metrics = validation_metrics or {}
        validation_energy = validation_energy or {}
        values = {"sim": 0.0}
        ukp_costs = {"sim": 0.0}
        for method in methods:
            if method == "sim":
                continue
            energy_method = "plm" if method == "ditto" else method
            metrics = validation_metrics.get(method)
            energy = validation_energy.get(energy_method)
            if metrics is None or energy is None:
                raise ValueError(
                    f"UKP requires validation F1 and average energy for {method}."
                )
            if metrics.get("n", 0) <= 0:
                raise ValueError(f"UKP requires a non-empty validation set for {method}.")
            f1 = float(metrics["f1"])
            average_energy = float(energy["avg_energy_per_pair_j"])
            if not math.isfinite(f1) or not 0.0 <= f1 <= 1.0:
                raise ValueError(f"Invalid validation F1 for {method}: {f1}.")
            if not math.isfinite(average_energy) or average_energy < 0.0:
                raise ValueError(
                    f"UKP requires non-negative finite validation energy per pair for "
                    f"{method}; got {average_energy} J."
                )
            values[method] = f1
            ukp_costs[method] = average_energy
        costs = ukp_costs
        return solve_ukp(args, examples, methods, costs, run_tag, matchers, values)

    if alloc == 'cc_mckp':
        validation_metrics = validation_metrics or {}
        validation_energy = validation_energy or {}
        values = {"sim": {"corner": 0.0, "non_corner": 0.0}}
        cc_mckp_costs = {"sim": 0.0}

        for method in methods:
            if method == "sim":
                continue
            energy_method = "plm" if method == "ditto" else method
            metrics = validation_metrics.get(method)
            energy = validation_energy.get(energy_method)

            corner_metrics = metrics.get("corner")
            non_corner_metrics = metrics.get("non_corner")
            if not isinstance(corner_metrics, dict) or not isinstance(non_corner_metrics, dict):
                raise ValueError(
                    f"CC-MCKP requires corner and non-corner validation accuracy "
                    f"for {method}."
                )
            if corner_metrics.get("n", 0) <= 0 or non_corner_metrics.get("n", 0) <= 0:
                raise ValueError(
                    f"CC-MCKP requires non-empty corner and non-corner validation "
                    f"sets for {method}."
                )

            corner_accuracy = float(corner_metrics["metrics"]["accuracy"])
            non_corner_accuracy = float(non_corner_metrics["metrics"]["accuracy"])
            corner_energy = energy.get("corner")
            non_corner_energy = energy.get("non_corner")
            if not isinstance(corner_energy, dict) or not isinstance(non_corner_energy, dict):
                raise ValueError(
                    f"CC-MCKP requires corner and non-corner validation energy for "
                    f"{method}."
                )
            corner_average_energy = float(
                corner_energy["avg_energy_per_pair_j"]
            )
            non_corner_average_energy = float(
                non_corner_energy["avg_energy_per_pair_j"]
            )

            for label, accuracy in (
                ("corner", corner_accuracy),
                ("non-corner", non_corner_accuracy),
            ):
                if not math.isfinite(accuracy) or not 0.0 <= accuracy <= 1.0:
                    raise ValueError(
                        f"Invalid {label} validation accuracy for {method}: "
                        f"{accuracy}."
                    )
            for label, average_energy in (
                ("corner", corner_average_energy),
                ("non-corner", non_corner_average_energy),
            ):
                if not math.isfinite(average_energy) or average_energy < 0.0:
                    raise ValueError(
                        f"CC-MCKP requires non-negative finite {label} validation "
                        f"energy per pair for {method}; got {average_energy} J."
                    )

            values[method] = {
                "corner": corner_accuracy,
                "non_corner": non_corner_accuracy,
            }
            average_energy = (corner_average_energy + non_corner_average_energy) / 2.0
            cc_mckp_costs[method] = average_energy
        costs = cc_mckp_costs
        return solve_cc_mckp(args, examples, methods, costs, run_tag, matchers, values)

    if alloc == 'sim_mckp':
        validation_metrics = validation_metrics or {}
        validation_energy = validation_energy or {}
        if args.sim_mckp_k <= 0:
            raise ValueError(f"SIM-MCKP k must be positive; got {args.sim_mckp_k}.")

        correct_fields = {"rf": "rf_correct", "ditto": "plm_correct", "llm": "llm_correct",}
        values = []
        sim_mckp_costs = {"sim": 0.0}
        paid_methods = [method for method in methods if method != "sim"]
        
        if not paid_methods:
            return solve_sim_mckp(args, examples, methods, sim_mckp_costs, run_tag, matchers, [{} for _ in examples])
        
        if not validation_pairs:
            raise ValueError("SIM-MCKP requires a non-empty validation set.")

        for method in paid_methods:
            if method not in correct_fields:
                raise ValueError(f"Unknown SIM-MCKP matcher: {method}")
            
            metrics = validation_metrics.get(method)
            if not isinstance(metrics, dict) or metrics.get("n", 0) <= 0:
                raise ValueError(f"SIM-MCKP requires non-empty validation results for {method}.")
            
            energy_method = "plm" if method == "ditto" else method
            energy = validation_energy.get(energy_method)
            
            if (not isinstance(energy, dict) or "avg_energy_per_pair_j" not in energy):
                raise ValueError(f"SIM-MCKP requires validation energy for {method}.")
            
            average_energy = float(energy["avg_energy_per_pair_j"])
            
            if not math.isfinite(average_energy) or average_energy < 0.0:
                raise ValueError(f"SIM-MCKP requires non-negative finite validation energy per pair for {method}; got {average_energy} J.")
            
            sim_mckp_costs[method] = average_energy

        def pair_similarity(left_tokens, right_tokens):
            intersection = len(left_tokens & right_tokens)
            union = len(left_tokens | right_tokens)
            if not union:
                return 1.0
            return intersection / union

        validation_tokens = [(token_set(pair.left), token_set(pair.right)) for pair in validation_pairs]

        k = min(args.sim_mckp_k, len(validation_pairs))

        for i, example in enumerate(examples):
            left_tokens = token_set(example.left)
            right_tokens = token_set(example.right)
            similarities = []
            for validation_index, validation_pair in enumerate(validation_pairs):
                validation_left, validation_right = validation_tokens[validation_index]
                
                similarity = max(
                    (pair_similarity(left_tokens, validation_left) + pair_similarity(right_tokens, validation_right)) / 2.0,
                    (pair_similarity(left_tokens, validation_right) + pair_similarity(right_tokens, validation_left)) / 2.0,
                )
                
                similarities.append((similarity, validation_index, validation_pair))
           
            nearest = sorted(similarities, key=lambda item: (-item[0], item[1]))[:k]

            pair_values = {}
            for method in paid_methods:
                correct_field = correct_fields[method]
                labels = [pair.label for _, _, pair in nearest]
                predictions = [
                    pair.label
                    if getattr(pair.validation_data, correct_field)
                    else 1 - pair.label
                    for _, _, pair in nearest
                ]
                pair_values[method] = binary_metrics(labels, predictions)["f1"]
            values.append(pair_values)

            if i % 100 == 0:
                print(f"pair {i}: nearest similarity={nearest[0][0]:.4f}, rewards={pair_values}")

        return solve_sim_mckp(args, examples, methods, sim_mckp_costs, run_tag, matchers, values)

    # parse allocation strategy and allocate pairs accordingly
    if alloc in {"conf", "confidence"}:
        # confidence calculates results directly since it has to perform inference across methods sequentially
        return run_confidence_allocation(args, examples, methods, costs, run_tag, matchers)
    # greedy/conservative allocation
    elif alloc == 'greedy' or alloc == 'conservative':
        allocation = single_paid_method_allocation(methods, args.budget, len(examples), costs, alloc)
    # uniform allocation across matchers
    else:
        allocation = uniform_allocation(methods, args.budget, len(examples), costs)
    shards = slice_by_allocation(examples, allocation)

    # use the allocation to dispatch the test set to corresponding methods
    all_rows = []
    by_method = {}
    for method in methods:
        shard = shards.get(method, [])
        if not shard:
            by_method[method] = {"n": 0, "cost": 0, "metrics": binary_metrics([], [])}
            continue
        print(f"Running {method} on {len(shard)} examples...", flush=True)
        if method not in matchers:
            raise ValueError(f"Unknown matcher: {method}")

        # run the matcher and collect the per-sample results
        preds = matchers[method]["predict"](shard)
        for ex, pred in zip(shard, preds):
            all_rows.append({"index": ex.index, "method": method, "label": ex.label, "pred": pred})

        # summarize results for this method
        by_method[method] = summarize_method(all_rows, method, unit_cost=costs.get(method, 0))

    # collect results and return
    all_rows.sort(key=lambda r: r["index"])
    overall = binary_metrics([r["label"] for r in all_rows], [r["pred"] for r in all_rows])
    result = {
        "task": args.task,
        "run_tag": run_tag,
        "allocation_policy": alloc,
        "budget": args.budget,
        "num_predicted": len(all_rows),
        "cost_profile": costs,
        "total_cost": sum(v.get("cost", 0) for v in by_method.values()),
        "allocation": allocation,
        "by_method": by_method,
        "overall": overall,
    }
    if args.predictions_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.predictions_out)), exist_ok=True)
        with open(args.predictions_out, "w", encoding="utf-8") as f:
            for row in all_rows:
                f.write(json.dumps(row) + "\n")
    return result

# ----------------------------- CLI -------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()

    # rng seed
    parser.add_argument("--run_id", type=int, default=0)

    # dataset to run (see config.json)
    parser.add_argument("--task", type=str, default="Structured/Beer")

    # RF args
    parser.add_argument("--rf_model_path", type=str, default=None)

    # Original Ditto args --> training settings for PLM finetuning
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--n_epochs", type=int, default=10)
    parser.add_argument("--finetuning", dest="finetuning", action="store_true")
    parser.add_argument("--save_model", dest="save_model", action="store_true")
    parser.add_argument("--logdir", type=str, default="checkpoints/")
    parser.add_argument("--lm", type=str, default="distilbert") # which PLM we finetune
    parser.add_argument("--fp16", dest="fp16", action="store_true")
    parser.add_argument("--da", type=str, default=None)
    parser.add_argument("--alpha_aug", type=float, default=0.8)
    parser.add_argument("--dk", type=str, default=None)
    parser.add_argument("--summarize", dest="summarize", action="store_true")
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--configs", type=str, default="configs.json")

    # llm args
    parser.add_argument("--llm_backend", choices=["hf", "openai"], default="hf")
    parser.add_argument("--openai_model", type=str, default="gpt-4o-mini")
    parser.add_argument("--openai_key_env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--hf_model", type=str, default="NECOUDBFM/Jellyfish-13B")
    parser.add_argument("--hf_dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--hf_4bit", action="store_true")
    parser.add_argument("--hf_device_map", type=str, default="auto")
    parser.add_argument("--hf_token_env", type=str, default="HUGGINGFACE_HUB_TOKEN")
    parser.add_argument("--llm_batch_size", type=int, default=8)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--print_every", type=int, default=25)

    # Unified pipeline args
    parser.add_argument("--methods", type=str, default="rf,ditto,llm")
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--costs", type=str, default="sim:0,rf:1,ditto:2,llm:3")
    parser.add_argument("--allocation", choices=["uniform", "conservative", "greedy", "conf", "confidence", "ukp", "cc_mckp", "sim_mckp"], default="uniform")
    parser.add_argument("--sim_mckp_k", type=int, default=25)
    parser.add_argument("--conf_promote_rates", type=str, default="0.50,0.25",
        help=(
            "Comma-separated promotion fractions between consecutive "
            "confidence stages, ordered from cheapest to most expensive. "
            "Example: 0.50,0.25 for RF -> Ditto -> LLM."
        ),
    )
    parser.add_argument("--sim_threshold", type=float, default=0.55,
                        help="Threshold for the costless token-Jaccard similarity baseline.")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on test examples before allocation.")
    parser.add_argument("--shuffle_inference", action="store_true")
    parser.add_argument("--output", type=str, default="allocation_results.jsonl")
    parser.add_argument("--predictions_out", type=str, default=None)

    return parser


def main() -> None:
    # intialize arguments, runtime, and dataset configuration
    parser = build_parser()
    hp = parser.parse_args()
    set_all_seeds(hp.run_id)
    config = load_task_config(hp.task, hp.configs)
    run_tag = "%s_lm=%s_da=%s_dk=%s_su=%s_size=%s_id=%d" % (
        hp.task, hp.lm, hp.da, hp.dk, hp.summarize, str(hp.size), hp.run_id
    )
    run_tag = run_tag.replace("/", "_")

    # start energy measure
    energy_utils.energy_info['start'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['start'] = time.time()

    # train/load the random forrest entity matching model
    torch.cuda.synchronize()
    rf_model = None
    if "rf" in hp.methods.split(","):
        # load from existing pretrained model
        if hp.rf_model_path and os.path.exists(hp.rf_model_path):
            if joblib is None:
                raise RuntimeError("joblib is required to load --rf_model_path.")
            print(f"=== Loading RF model from {hp.rf_model_path} ===", flush=True)
            rf_model = joblib.load(hp.rf_model_path)
        # train the random forrest with training set
        else:
            print("=== Training RF baseline ===", flush=True)
            trainset, _, _ = prepare_ditto_files(config, hp)
            train_examples = read_ditto_file(trainset, limit=hp.size or 0)
            rf_model = train_rf_model(train_examples, seed=hp.run_id)
            if hp.rf_model_path:
                if joblib is None:
                    raise RuntimeError("joblib is required to save --rf_model_path.")
                os.makedirs(os.path.dirname(os.path.abspath(hp.rf_model_path)), exist_ok=True)
                joblib.dump(rf_model, hp.rf_model_path)
                print(f"Saved RF model to {hp.rf_model_path}", flush=True)
            print("...done!")

    torch.cuda.synchronize()
    energy_utils.energy_info['post_rf_training'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['post_rf_training'] = time.time()

    # train the PLM using DITTO
    if "ditto" in hp.methods.split(","):
        print("=== Training Ditto ===", flush=True)
        train_ditto_model(config, run_tag, hp)
        print("...done!")

    torch.cuda.synchronize()
    energy_utils.energy_info['post_plm_training'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['post_plm_training'] = time.time()

    # for knapsack allocation, run validation to get F1 and energy per pair for each method
    validation_pairs = []
    validation_metrics = {}
    validation_energy = {}
    if hp.allocation in ["ukp", "cc_mckp", "sim_mckp"]:
        print("=== Running matcher validation ===", flush=True)
        validation_metrics, validation_energy, validation_pairs = run_validation(hp, config, rf_model)
        print(json.dumps(validation_metrics, indent=2), flush=True)

    # invoke the allocation and inference using the trained models
    print("=== Running allocation inference ===", flush=True)
    result = run_alloc_inference(hp, config, run_tag, rf_model, alloc=hp.allocation, validation_metrics=validation_metrics, validation_energy=validation_energy, validation_pairs=validation_pairs)
    result["validation"] = validation_metrics
    torch.cuda.synchronize()
    energy_utils.energy_info['post_inference'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['post_inference'] = time.time()
    print("...done!")
    print(json.dumps(result, indent=2), flush=True)
    write_jsonl(hp.output, result)
    print(f"Wrote allocation summary to {hp.output}", flush=True)
    energy_report = energy_utils.energy_summary(validation_energy)
    write_batch_testing_csv(hp, result, energy_report)

if __name__ == "__main__":
    main()
