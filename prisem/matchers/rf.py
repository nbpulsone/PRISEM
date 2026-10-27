from typing import List, Tuple

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import Pipeline

from prisem.data_utils import PairExample, rf_features

import torch
import prisem.energy_utils as energy_utils
import pynvml
import time

# ----------------------------- RF baseline -----------------------------------
def train_rf_model(train_examples: List[PairExample], seed: int = 0) -> Pipeline:
    if RandomForestClassifier is None or DictVectorizer is None or Pipeline is None:
        raise RuntimeError("scikit-learn is required for --mode train_rf/all.")
    X = [rf_features(ex.left, ex.right) for ex in train_examples]
    y = [ex.label for ex in train_examples]
    model = Pipeline([
        ("vec", DictVectorizer(sparse=False)),
        ("rf", RandomForestClassifier(
            n_estimators=150,
            criterion="gini",
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )),
    ])
    model.fit(X, y)
    return model


def predict_rf_pairs_with_probs(model: Pipeline, examples: List[PairExample]) -> Tuple[List[int], List[float]]:
    X = [rf_features(ex.left, ex.right) for ex in examples]
    torch.cuda.synchronize()
    energy_utils.energy_info['pre_rf_inference'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['pre_rf_inference'] = time.time()
    preds = [int(x) for x in model.predict(X)]

    probs_raw = model.predict_proba(X)
    classes = list(model.named_steps["rf"].classes_)
    pos_col = classes.index(1)
    probs = [float(row[pos_col]) for row in probs_raw]
    energy_utils.energy_info['post_rf_inference'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['post_rf_inference'] = time.time()
    energy_utils.rf_pairs = len(preds)
    return preds, probs

def predict_rf_pairs_with_confidence(model: Pipeline, examples: List[PairExample]) -> Tuple[List[int], List[float]]:
    preds, probs = predict_rf_pairs_with_probs(model, examples)
    confidence = [abs(p - 0.5) for p in probs]
    return preds, confidence

def predict_rf_pairs(model: Pipeline, examples: List[PairExample]) -> List[int]:
    preds, _ = predict_rf_pairs_with_probs(model, examples)
    return preds
