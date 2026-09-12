from prisem.data_utils import PairExample
from typing import Dict, List

def parse_costs(cost_str: str) -> Dict[str, int]:
    costs: Dict[str, int] = {}
    for item in cost_str.split(","):
        if not item.strip():
            continue
        name, val = item.split(":", 1)
        costs[name.strip()] = int(val)
    return costs


def uniform_allocation(methods: List[str], budget: int, n_total: int, costs: Dict[str, int]) -> Dict[str, int]:
    """Uniformly split budget across paid methods; leftover pairs go to sim."""
    alloc = {m: 0 for m in methods}
    alloc.setdefault("sim", 0)
    paid = paid_methods(methods, costs)
    if not paid:
        alloc["sim"] = n_total
        return alloc

    # Evenly split budget dollars across paid methods.
    per_method_budget = max(0, budget) // len(paid)
    remainder_budget = max(0, budget) % len(paid)
    budget_left = {
        m: per_method_budget + (1 if i < remainder_budget else 0)
        for i, m in enumerate(paid)
    }

    # Assign pairs round-robin so expensive methods are not starved by RF.
    assigned = 0
    while assigned < n_total:
        made_progress = False
        for m in paid:
            c = max(1, costs[m])
            if assigned < n_total and budget_left[m] >= c:
                alloc[m] += 1
                budget_left[m] -= c
                assigned += 1
                made_progress = True
        if not made_progress:
            break

    # Anything not covered by paid methods gets the costless fallback.
    alloc["sim"] += n_total - assigned
    return alloc


def paid_methods(methods: List[str], costs: Dict[str, int]) -> List[str]:
    """Methods with positive cost. The costless sim fallback is excluded."""
    return [m for m in methods if costs.get(m, 0) > 0 and m != "sim"]


def single_paid_method_allocation(
    methods: List[str],
    budget: int,
    n_total: int,
    costs: Dict[str, int],
    strategy: str,
) -> Dict[str, int]:
    """Naive budget allocation with costless similarity fallback.

    conservative: spend the budget on the cheapest paid method, rest -> sim.
    greedy:       spend the budget on the most expensive paid method, rest -> sim.
    """
    paid = paid_methods(methods, costs)
    if not paid:
        return {"sim": n_total}

    if strategy == "conservative":
        chosen = sorted(paid, key=lambda m: (costs[m], m))[0]
    elif strategy == "greedy":
        chosen = sorted(paid, key=lambda m: (-costs[m], m))[0]
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    k_paid = min(n_total, max(0, budget) // max(1, costs[chosen]))
    allocation = {m: 0 for m in methods}
    allocation.setdefault("sim", 0)
    allocation[chosen] = k_paid
    allocation["sim"] = n_total - k_paid
    return allocation

def slice_by_allocation(examples: List[PairExample], allocation: Dict[str, int]) -> Dict[str, List[PairExample]]:
    out: Dict[str, List[PairExample]] = {}
    cursor = 0
    for method, k in allocation.items():
        out[method] = examples[cursor: cursor + k]
        cursor += k
    return out
