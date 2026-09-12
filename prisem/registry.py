from prisem.matchers.sim import predict_sim_pairs
from prisem.matchers.rf import (
    predict_rf_pairs,
    predict_rf_pairs_with_confidence,
)
from prisem.matchers.plm import (
    predict_ditto_pairs,
    predict_ditto_pairs_with_confidence,
)
from prisem.matchers.llm import predict_llm_pairs

def build_matcher_registry(args, config, rf_model):
    """Map matcher names to their inference capabilities"""

    return {
        "sim": {
            "predict": lambda examples: predict_sim_pairs(args, examples),
            "predict_with_confidence": None,
        },

        "rf": {
            "predict": lambda examples: predict_rf_pairs(rf_model, examples),
            "predict_with_confidence": (lambda examples: predict_rf_pairs_with_confidence(rf_model,examples,)),
        },

        "ditto": {
            "predict": lambda examples: predict_ditto_pairs(args, examples, config),
            "predict_with_confidence": (lambda examples: predict_ditto_pairs_with_confidence(args, examples, config)),
        },

        "llm": {
            "predict": lambda examples: predict_llm_pairs(args, examples),
            "predict_with_confidence": None,
        },
    }


