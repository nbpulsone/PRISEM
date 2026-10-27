import numpy as np
from typing import List
from prisem.data_utils import PairExample, jaccard, parse_ditto_kv

import torch
import pynvml
import time
import prisem.energy_utils as energy_utils

# ----------------------------- Costless similarity baseline -------------------
def sim_score_pair(left: str, right: str) -> float:
    """Zero-cost, no-training EM score based on token Jaccard similarity.

    Uses a simple average of:
      1) full-record token Jaccard over all parsed values, and
      2) mean token Jaccard over attributes present on both sides.
    This gives a deterministic fallback matcher for examples not sent to a paid model.
    """
    lkv, rkv = parse_ditto_kv(left), parse_ditto_kv(right)
    left_text = " ".join(lkv.values()) if lkv else left
    right_text = " ".join(rkv.values()) if rkv else right

    record_sim = jaccard(left_text, right_text)

    shared_attrs = sorted(set(lkv) & set(rkv))
    attr_sims = [jaccard(lkv[a], rkv[a]) for a in shared_attrs if lkv.get(a) or rkv.get(a)]
    if attr_sims:
        return 0.5 * record_sim + 0.5 * float(np.mean(attr_sims))
    return record_sim


def predict_sim_pairs(args, examples: List[PairExample]) -> List[int]:
    """Predict with the no-training similarity baseline."""
    threshold = float(args.sim_threshold)
    torch.cuda.synchronize()
    energy_utils.energy_info['pre_sim_inference'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['pre_sim_inference'] = time.time()
    preds = [1 if sim_score_pair(ex.left, ex.right) >= threshold else 0 for ex in examples]
    torch.cuda.synchronize()
    energy_utils.energy_info['post_sim_inference'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['post_sim_inference'] = time.time()
    energy_utils.sim_pairs = len(preds)
    return preds
