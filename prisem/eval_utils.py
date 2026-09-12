from typing import Dict, List, Optional, Sequence

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

# ----------------------------- Metrics/output --------------------------------
def binary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    if not y_true:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def summarize_method(rows: List[Dict], method: str, unit_cost: int, charged_n: Optional[int] = None) -> Dict:
    method_rows = [
        row for row in rows
        if row["method"] == method
    ]

    golds = [row["label"] for row in method_rows]
    preds = [row["pred"] for row in method_rows]

    if charged_n is None:
        charged_n = len(method_rows)

    return {
        "n": len(method_rows),
        "n_final_predictions": len(method_rows),
        "n_charged": charged_n,
        "gold_pos": int(sum(golds)),
        "pred_pos": int(sum(preds)),
        "unit_cost": unit_cost,
        "cost": charged_n * unit_cost,
        "metrics": binary_metrics(golds, preds),
    }
