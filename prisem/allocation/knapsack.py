import json
import os

from ortools.linear_solver import pywraplp

from prisem.eval_utils import binary_metrics, summarize_method
from prisem.allocation.static import slice_by_allocation


def solve_ukp(args, examples, methods, costs, run_tag, matchers, values):
    num_pairs = len(examples)
    inference_methods = list(methods)
    if "sim" not in inference_methods:
        inference_methods.append("sim")

    item_methods = [method for method in inference_methods if method != "sim"]
    weights = [costs[method] for method in item_methods]
    item_values = [values[method] for method in item_methods]
    capacity = max(0, args.budget)

    solver = pywraplp.Solver.CreateSolver("CBC")
    if solver is None:
        raise RuntimeError("OR-Tools could not create the CBC solver.")

    item_counts = [
        solver.IntVar(0, num_pairs, f"count_{i}")
        for i in range(len(item_methods))
    ]
    if item_counts:
        solver.Add(sum(item_counts) <= num_pairs)
        solver.Add(
            sum(weight * count for weight, count in zip(weights, item_counts))
            <= capacity
        )

    objective = solver.Objective()
    for item_value, count in zip(item_values, item_counts):
        objective.SetCoefficient(count, item_value)
    objective.SetMaximization()

    status = solver.Solve()
    if status != pywraplp.Solver.OPTIMAL:
        raise RuntimeError(f"OR-Tools knapsack solver failed with status {status}.")

    allocation = {method: 0 for method in inference_methods}
    for method, count in zip(item_methods, item_counts):
        allocation[method] = int(round(count.solution_value()))
    allocation["sim"] = num_pairs - sum(allocation.values())

    print(f"\n\nAllocation result: {allocation}")

    shards = slice_by_allocation(examples, allocation)
    all_rows = []
    by_method = {}
    for method in inference_methods:
        shard = shards.get(method, [])
        if not shard:
            by_method[method] = summarize_method(
                all_rows, method, unit_cost=costs.get(method, 0)
            )
            continue
        if method not in matchers:
            raise ValueError(f"Unknown matcher: {method}")

        predictions = matchers[method]["predict"](shard)
        for example, prediction in zip(shard, predictions):
            all_rows.append({
                "index": example.index,
                "method": method,
                "label": example.label,
                "pred": prediction,
            })
        by_method[method] = summarize_method(
            all_rows, method, unit_cost=costs.get(method, 0)
        )

    all_rows.sort(key=lambda row: row["index"])
    result = {
        "task": args.task,
        "run_tag": run_tag,
        "allocation_policy": "ukp",
        "budget": args.budget,
        "cost_unit": "joules_per_pair",
        "num_predicted": len(all_rows),
        "cost_profile": costs,
        "total_cost": sum(method_result["cost"] for method_result in by_method.values()),
        "allocation": allocation,
        "by_method": by_method,
        "overall": binary_metrics(
            [row["label"] for row in all_rows],
            [row["pred"] for row in all_rows],
        ),
    }

    if args.predictions_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.predictions_out)), exist_ok=True)
        with open(args.predictions_out, "w", encoding="utf-8") as output_file:
            for row in all_rows:
                output_file.write(json.dumps(row) + "\n")

    return result
