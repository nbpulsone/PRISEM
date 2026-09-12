from typing import Dict

import numpy as np

from prisem.allocation.static import paid_methods
from prisem.eval_utils import binary_metrics, summarize_method

def run_confidence_allocation(args, examples, methods, costs, run_tag, matchers) -> Dict:
    """
    Confidence-based cascading allocation.
    """
    # build cheapest -> most expensive paid matcher chain
    paid_chain = sorted(paid_methods(methods, costs), key=lambda m: costs[m])

    # no paid methods -> send everything to sim.
    if not paid_chain:
        sim_preds = matchers["sim"]["predict"](examples)
        all_rows = [{"index": ex.index, "method": "sim", "label": ex.label, "pred": pred} for ex, pred in zip(examples, sim_preds)]

        by_method = {"sim": summarize_method(all_rows,"sim", unit_cost=costs.get("sim", 0))}

        return {
            "task": args.task,
            "run_tag": run_tag,
            "allocation_policy": "confidence",
            "budget": args.budget,
            "num_predicted": len(all_rows),
            "cost_profile": costs,
            "total_cost": 0,
            "allocation": {"sim": len(all_rows)},
            "charged_allocation": {"sim": len(all_rows)},
            "by_method": by_method,
            "overall": binary_metrics(
                [r["label"] for r in all_rows],
                [r["pred"] for r in all_rows],
            ),
        }

    # make sure the matchers check out
    for method in paid_chain:
        if method not in matchers:
            raise ValueError(
                f"Confidence allocation requested unknown matcher: {method}"
            )

    # parse promotion fractions and make sure there is the right number of them
    promote_rates = [float(x.strip()) for x in args.conf_promote_rates.split(",") if x.strip()]
    expected_num_rates = max(0, len(paid_chain) - 1)
    if len(promote_rates) != expected_num_rates:
        raise ValueError(
            f"Confidence chain {paid_chain} requires "
            f"{expected_num_rates} promotion rate(s), but received "
            f"{len(promote_rates)}: {promote_rates}"
        )
    if any(rate < 0.0 or rate > 1.0 for rate in promote_rates):
        raise ValueError(
            "--conf_promote_rates values must be between 0 and 1."
        )

    # every non-final stage must expose confidence (see matcher registry)
    for method in paid_chain[:-1]:
        if matchers[method]["predict_with_confidence"] is None:
            raise ValueError(
                f"Matcher '{method}' is an intermediate confidence "
                "stage but does not provide confidence scores."
            )

    # estimate expected cascading cost per initial example
    expected_cost_per_example = 0.0
    reach_fraction = 1.0
    for i, method in enumerate(paid_chain):
        expected_cost_per_example += (reach_fraction * costs.get(method, 0))
        if i < len(promote_rates):
            reach_fraction *= promote_rates[i]
    first_method = paid_chain[0]
    first_cost = max(1, costs.get(first_method, 1))

    # decide how many examples can enter the paid cascade
    if args.budget < first_cost:
        n_paid = 0
    else:
        n_paid = min(len(examples), max(1, int(args.budget // expected_cost_per_example)),)

    paid_examples = examples[:n_paid]
    sim_examples = examples[n_paid:]

    # final prediction/method for each example entering cascade
    final_preds = [0] * n_paid
    final_methods = [first_method] * n_paid

    # number of times each matcher actually ran
    charged_counts = {method: 0 for method in ["sim"] + paid_chain}
    total_cost = 0

    # local indices into paid_examples currently reaching this stage
    stage_indices = list(range(n_paid))

    # compute allocation dynamically during inference 
    for stage_i, method in enumerate(paid_chain):
        if not stage_indices:
            break
        stage_examples = [paid_examples[i] for i in stage_indices]
        is_final_stage = stage_i == len(paid_chain) - 1
        print(
            f"Running confidence stage {stage_i + 1}/"
            f"{len(paid_chain)}: {method} "
            f"on {len(stage_examples)} examples...",
            flush=True,
        )

        # run matcher (intermediate stages need confidence values)
        if not is_final_stage:
            preds, confidence = (matchers[method]["predict_with_confidence"](stage_examples))
        # final stage only needs ordinary predictions.
        else:
            preds = matchers[method]["predict"](stage_examples)
            confidence = None

        # record actual usage/cost
        charged_counts[method] += len(stage_examples)
        total_cost += (len(stage_examples)* costs.get(method, 0))

        # latest prediction becomes the current final prediction
        for local_i, pred in zip(stage_indices, preds):
            final_preds[local_i] = pred
            final_methods[local_i] = method
        if is_final_stage:
            break

        # determine how many examples to promote
        next_method = paid_chain[stage_i + 1]
        next_cost = max(1, costs.get(next_method, 1))
        desired_promotions = int(np.floor(promote_rates[stage_i] * len(stage_examples)))
        budget_remaining = max(0, args.budget - total_cost)
        max_affordable = (budget_remaining // next_cost)
        k_promote = min(desired_promotions, max_affordable)
        if k_promote <= 0:
            stage_indices = []
            continue

        # lower confidence = more uncertain = promote first
        least_confident_positions = sorted(range(len(stage_examples)), key=lambda i: confidence[i])[:k_promote]
        stage_indices = [stage_indices[i]for i in least_confident_positions]
        print(f"Promoting {len(stage_indices)} least-confident {method} predictions to {next_method}...", flush=True,)

    # collect final paid predictions
    all_rows = []
    for ex, pred, method in zip(paid_examples, final_preds, final_methods):
        all_rows.append({"index": ex.index, "method": method, "label": ex.label, "pred": pred})

    # costless fallback (sim)
    if sim_examples:
        print(f"Sending remaining {len(sim_examples)} examples to sim fallback...", flush=True,)
        sim_preds = matchers["sim"]["predict"](sim_examples)
        for ex, pred in zip(sim_examples, sim_preds):
            all_rows.append({"index": ex.index, "method": "sim", "label": ex.label, "pred": pred})
    charged_counts["sim"] = len(sim_examples)

    # build per-method summaries
    summary_methods = ["sim"] + paid_chain
    by_method = {
        method: summarize_method(
            all_rows,
            method,
            unit_cost=costs.get(method, 0),
            charged_n=charged_counts.get(method, 0),
        )
        for method in summary_methods
    }
    all_rows.sort(key=lambda r: r["index"])
    overall = binary_metrics([r["label"] for r in all_rows], [r["pred"] for r in all_rows])

    # return result metrics and prediction results
    return {
        "task": args.task,
        "run_tag": run_tag,
        "allocation_policy": "confidence",
        "budget": args.budget,
        "num_predicted": len(all_rows),
        "cost_profile": costs,
        "total_cost": total_cost,
        "confidence_params": {
            "method_chain": paid_chain,
            "promote_rates": promote_rates,
            "expected_cost_per_example": (expected_cost_per_example),
            "n_paid": n_paid,
        },
        "allocation": {m: by_method[m]["n_final_predictions"] for m in by_method},
        "charged_allocation": {m: by_method[m]["n_charged"] for m in by_method},
        "by_method": by_method,
        "overall": overall,
    }