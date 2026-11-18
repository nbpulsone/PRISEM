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

def solve_cc_mckp(args, examples, methods, costs, run_tag, matchers, values):
    inference_methods = list(methods)
    if "sim" not in inference_methods:
        inference_methods.append("sim")

    paid_methods = [method for method in inference_methods if method != "sim"]
    corner_examples = [example for example in examples if example.cc == 1]
    non_corner_examples = [example for example in examples if example.cc == 0]
    class_examples = {
        "corner": corner_examples,
        "non_corner": non_corner_examples,
    }
    class_names = ("corner", "non_corner")
    capacity = max(0, args.budget)

    solver = pywraplp.Solver.CreateSolver("CBC")
    if solver is None:
        raise RuntimeError("OR-Tools could not create the CBC solver.")

    item_methods = paid_methods + ["sim"]
    counts = {}
    for class_name in class_names:
        class_size = len(class_examples[class_name])
        counts[class_name] = {
            method: solver.IntVar(0, class_size, f"count_{class_name}_{method}",)
            for method in item_methods
        }
        solver.Add(sum(counts[class_name].values()) == class_size)

    solver.Add(
        sum(
            costs[method] * counts[class_name][method]
            for class_name in class_names
            for method in item_methods
        )
        <= capacity
    )

    objective = solver.Objective()
    for class_name in class_names:
        for method in item_methods:
            reward = 0.0 if method == "sim" else values[method][class_name]
            objective.SetCoefficient(counts[class_name][method], reward)
    objective.SetMaximization()

    status = solver.Solve()
    if status != pywraplp.Solver.OPTIMAL:
        raise RuntimeError(f"OR-Tools corner-case MCKP solver failed with status {status}.")

    allocation_by_class = {}
    allocation = {method: 0 for method in inference_methods}
    for class_name in class_names:
        class_allocation = {}
        for method in item_methods:
            count = int(round(counts[class_name][method].solution_value()))
            class_allocation[method] = count
            allocation[method] = allocation.get(method, 0) + count
        allocation_by_class[class_name] = class_allocation

    if sum(allocation.values()) != len(examples):
        raise RuntimeError("CC-MCKP allocation did not cover all test pairs exactly once.")

    for class_name in class_names:
        if sum(allocation_by_class[class_name].values()) != len(class_examples[class_name]):
            raise RuntimeError(f"CC-MCKP allocation did not cover every {class_name} pair exactly once.")

    print(f"\n\nCC-MCKP allocation result: {allocation}")
    print(f"CC-MCKP allocation by class: {allocation_by_class}")

    all_rows = []
    by_method = {}
    for class_name in class_names:
        cursor = 0
        for method in inference_methods:
            count = allocation_by_class[class_name].get(method, 0)
            shard = class_examples[class_name][cursor:cursor + count]
            cursor += count
            if not shard:
                continue
            if method not in matchers:
                raise ValueError(f"Unknown matcher: {method}")

            predictions = matchers[method]["predict"](shard)
            if len(predictions) != len(shard):
                raise RuntimeError(
                    f"{method} returned {len(predictions)} predictions "
                    f"for {len(shard)} {class_name} examples."
                )
            for example, prediction in zip(shard, predictions):
                all_rows.append({
                    "index": example.index,
                    "method": method,
                    "label": example.label,
                    "pred": prediction,
                    "cc": example.cc,
                })

    all_rows.sort(key=lambda row: row["index"])
    for method in inference_methods:
        method_rows = [row for row in all_rows if row["method"] == method]
        if not method_rows:
            by_method[method] = summarize_method(
                all_rows,
                method,
                unit_cost=costs.get(method, 0),
            )
            continue
        by_method[method] = summarize_method(
            all_rows,
            method,
            unit_cost=costs.get(method, 0),
        )

    result = {
        "task": args.task,
        "run_tag": run_tag,
        "allocation_policy": "cc_mckp",
        "budget": args.budget,
        "cost_unit": "joules_per_pair",
        "num_predicted": len(all_rows),
        "cost_profile": costs,
        "total_cost": sum(
            method_result["cost"] for method_result in by_method.values()
        ),
        "allocation": allocation,
        "allocation_by_class": allocation_by_class,
        "by_method": by_method,
        "overall": binary_metrics(
            [row["label"] for row in all_rows],
            [row["pred"] for row in all_rows],
        ),
    }

    if args.predictions_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.predictions_out)), exist_ok=True,)
        with open(args.predictions_out, "w", encoding="utf-8") as output_file:
            for row in all_rows:
                output_file.write(json.dumps(row) + "\n")

    return result
