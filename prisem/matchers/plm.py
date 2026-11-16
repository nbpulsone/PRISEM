import sys
import os
import json
import torch
from typing import Dict, List, Optional, Tuple
from prisem.data_utils import PairExample
import pynvml
import time
import prisem.energy_utils as energy_utils
# Ditto imports are kept exactly where the original script expected them.
sys.path.insert(0, "Snippext_public")

# Core Ditto
try:
    from torch.utils import data as torch_data
    from ditto_light.dataset import DittoDataset
    from ditto_light.ditto import (
        train as ditto_train,
        DittoModel,
        evaluate as ditto_evaluate,
    )
except ImportError:
    torch_data = None
    DittoDataset = None
    ditto_train = None
    DittoModel = None
    ditto_evaluate = None

# Optional Ditto preprocessing (summarizer, domain knowlege injection, etc.)
try:
    from ditto_light.summarize import Summarizer
except ImportError:
    Summarizer = None

try:
    from ditto_light.knowledge import (ProductDKInjector, GeneralDKInjector)
except ImportError:
    ProductDKInjector = None
    GeneralDKInjector = None

def load_task_config(task: str, configs_path: str) -> Dict:
    with open(configs_path, "r", encoding="utf-8") as f:
        configs = json.load(f)
    configs = {conf["name"]: conf for conf in configs}
    if task not in configs:
        raise KeyError(f"Task {task!r} not found in {configs_path}.")
    return configs[task]


def prepare_ditto_files(config: Dict, hp) -> Tuple[str, str, str]:
    trainset, validset, testset = config["trainset"], config["validset"], config["testset"]
    if hp.summarize:
        if Summarizer is None:
            raise RuntimeError("Ditto Summarizer import failed.")
        summarizer = Summarizer(config, lm=hp.lm)
        trainset = summarizer.transform_file(trainset, max_len=hp.max_len)
        validset = summarizer.transform_file(validset, max_len=hp.max_len)
        testset = summarizer.transform_file(testset, max_len=hp.max_len)
    if hp.dk is not None:
        if hp.dk == "product":
            injector = ProductDKInjector(config, hp.dk)
        else:
            injector = GeneralDKInjector(config, hp.dk)
        trainset = injector.transform_file(trainset)
        validset = injector.transform_file(validset)
        testset = injector.transform_file(testset)
    return trainset, validset, testset


def train_ditto_model(config: Dict, run_tag: str, hp) -> None:
    if DittoDataset is None or ditto_train is None:
        raise RuntimeError("Ditto imports failed. Check Snippext_public/ditto_light.")
    trainset, validset, testset = prepare_ditto_files(config, hp)
    train_dataset = DittoDataset(trainset, lm=hp.lm, max_len=hp.max_len, size=hp.size, da=hp.da)
    valid_dataset = DittoDataset(validset, lm=hp.lm)
    test_dataset = DittoDataset(testset, lm=hp.lm)
    ditto_train(train_dataset, valid_dataset, test_dataset, run_tag, hp)


def _load_trained_ditto_model(args, config: Dict):
    """Load the checkpoint saved by ditto_light.ditto.train(...).

    The Megagon Ditto training code saves to:
        {logdir}/{task}/model.pt
    when --save_model is passed.
    """
    if DittoModel is None:
        raise RuntimeError("Could not import DittoModel from ditto_light.ditto.")

    ckpt_path = os.path.join(args.logdir, args.task, "model.pt")
    if not os.path.exists(ckpt_path):
        raise RuntimeError(
            f"Ditto checkpoint not found at {ckpt_path}. Add --save_model to your run "
            "when using --mode all or --mode train_ditto, then rerun."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DittoModel(device=device, lm=args.lm, alpha_aug=args.alpha_aug)
    saved_state = torch.load(ckpt_path, map_location=lambda storage, loc: storage)
    state_dict = saved_state["model"] if isinstance(saved_state, dict) and "model" in saved_state else saved_state

    # If the checkpoint was saved from DataParallel/Apex, keys may be prefixed.
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module."):]
        cleaned[k] = v
    model.load_state_dict(cleaned, strict=False)
    model.to(device)
    model.eval()
    return model


def _tune_ditto_threshold(args, config: Dict, model) -> float:
    """Tune threshold on validation set, matching Ditto's own evaluate(...) behavior."""
    if ditto_evaluate is None or torch_data is None:
        return 0.5
    _, validset, _ = prepare_ditto_files(config, args)
    valid_dataset = DittoDataset(validset, max_len=args.max_len, lm=args.lm)
    valid_iter = torch_data.DataLoader(
        dataset=valid_dataset,
        batch_size=max(1, args.batch_size * 16),
        shuffle=False,
        num_workers=0,
        collate_fn=DittoDataset.pad,
    )
    _, threshold = ditto_evaluate(model, valid_iter, threshold=None)
    return float(threshold)


def predict_ditto_pairs_with_probs(args, examples: List[PairExample], config: Optional[Dict] = None, threshold: Optional[float] = None) -> Tuple[List[int], List[float]]:
    """ predict Ditto labels and positive-class probabilities """
    if DittoDataset is None or torch_data is None:
        raise RuntimeError("Ditto imports failed. Check Snippext_public/ditto_light.")

    if config is None:
        config = load_task_config(args.task, args.configs)

    torch.cuda.synchronize()
    energy_utils.energy_info['pre_plm_inference'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['pre_plm_inference'] = time.time()

    model = _load_trained_ditto_model(args, config)
    if threshold is None:
        threshold = _tune_ditto_threshold(args, config, model)

    lines = [f"{ex.left}\t{ex.right}\t{ex.label}" for ex in examples]
    dataset = DittoDataset(lines, max_len=args.max_len, lm=args.lm)
    iterator = torch_data.DataLoader(dataset=dataset, batch_size=max(1, args.batch_size * 16), shuffle=False, num_workers=0, collate_fn=DittoDataset.pad)
    energy_utils.plm_batch_size = max(1, args.batch_size * 16)
    print(f"args.batch_size: {args.batch_size}, actual batch size: {max(1, args.batch_size * 16)}")

    torch.cuda.synchronize()
    energy_utils.energy_info['post_plm_preprocessing'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['post_plm_preprocessing'] = time.time()

    probs = []
    with torch.no_grad():
        for x, _ in iterator:
            torch.cuda.synchronize()
            batch_energy_start = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
            logits = model(x)
            batch_probs = logits.softmax(dim=1)[:, 1]
            probs.extend(batch_probs.cpu().tolist())
            torch.cuda.synchronize()
            batch_energy_end = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
            energy_utils.plm_batch_inference_energy.append((batch_energy_end - batch_energy_start) / 1)
    preds = [int(p > threshold) for p in probs]

    torch.cuda.synchronize()
    energy_utils.energy_info['post_plm_inference'] = pynvml.nvmlDeviceGetTotalEnergyConsumption(energy_utils.dev_handle)
    energy_utils.time_info['post_plm_inference'] = time.time()
    return preds, probs

def predict_ditto_pairs_with_confidence(args, examples: List[PairExample], config: Optional[Dict] = None) -> Tuple[List[int], List[float]]:
    preds, probs = predict_ditto_pairs_with_probs(args, examples, config)
    confidence = [abs(p - 0.5) for p in probs]
    return preds, confidence

def predict_ditto_pairs(args, examples: List[PairExample], config: Optional[Dict] = None) -> List[int]:
    preds, _ = predict_ditto_pairs_with_probs(args, examples, config)
    return preds
