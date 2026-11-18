import pynvml
import csv
from typing import Dict, Optional

pynvml.nvmlInit()
dev_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
energy_info = {'start': 0, 'post_rf_training': 0, 'post_plm_training': 0, 'pre_sim_inference':0, 'post_sim_inference': 0, 'pre_rf_inference': 0, 'post_rf_inference': 0, 'pre_plm_inference': 0, 'post_plm_preprocessing': 0, 'post_plm_inference': 0, 'pre_llm_inference': 0, 'post_llm_inference': 0, 'post_inference': 0}
time_info = {'start': 0, 'post_rf_training': 0, 'post_plm_training': 0, 'pre_sim_inference':0, 'post_sim_inference': 0, 'pre_rf_inference': 0, 'post_rf_inference': 0, 'pre_plm_inference': 0, 'post_plm_preprocessing': 0, 'post_plm_inference': 0, 'pre_llm_inference': 0, 'post_llm_inference': 0, 'post_inference': 0}

sim_pairs = 0
rf_pairs = 0
plm_batch_inference_energy = []
plm_batch_inference_time = []
plm_batch_size = 0
llm_batch_inference_energy = []
llm_pair_inference_energy = []
llm_pair_inference_time = []
    
def energy_summary(validation_energy: Optional[Dict[str, Dict[str, float]]] = None):
    # TOTAL
    total_energy = (energy_info['post_inference'] - energy_info['start']) / 1000
    total_time = (time_info['post_inference'] - time_info['start'])

    # PLM TRAINING
    plm_training_energy = (energy_info['post_plm_training'] - energy_info['start']) / 1000
    plm_training_time = (time_info['post_plm_training'] - time_info['start'])

    # RF TRAINING
    rf_training_energy = (energy_info['post_rf_training'] - energy_info['start']) / 1000
    rf_training_time = (time_info['post_rf_training'] - time_info['start'])

    # SIM INFERENCE
    total_sim_inference_energy = (
        (energy_info['post_sim_inference'] - energy_info['pre_sim_inference']) / 1000
        if sim_pairs else 0
    )
    total_sim_inference_time = (
        time_info['post_sim_inference'] - time_info['pre_sim_inference']
        if sim_pairs else 0
    )
    avg_sim_inference_energy = total_sim_inference_energy / max(1, sim_pairs)
    avg_sim_inference_time = total_sim_inference_time / max(1, sim_pairs)

    # RF INFERENCE
    total_rf_inference_energy = (
        (energy_info['post_rf_inference'] - energy_info['pre_rf_inference']) / 1000
        if rf_pairs else 0
    )
    total_rf_inference_time = (
        time_info['post_rf_inference'] - time_info['pre_rf_inference']
        if rf_pairs else 0
    )
    avg_rf_inference_energy = total_rf_inference_energy / max(1, rf_pairs)
    avg_rf_inference_time = total_rf_inference_time / max(1, rf_pairs)
    total_rf_energy = rf_training_energy + total_rf_inference_energy
    total_rf_time = rf_training_time + total_rf_inference_time

    # PLM INFERENCE
    plm_preprocessing_energy = (energy_info['post_plm_preprocessing'] - energy_info['pre_plm_inference']) / 1000
    avg_plm_batch_inference_energy = (sum(plm_batch_inference_energy) / len(plm_batch_inference_energy) / 1000 if plm_batch_inference_energy else 0)
    avg_plm_pair_inference_energy = (sum(plm_batch_inference_energy) / plm_batch_size / 1000 if plm_batch_inference_energy else 0)
    avg_plm_batch_inference_time = (sum(plm_batch_inference_time) / len(plm_batch_inference_time) if plm_batch_inference_time else 0)
    total_plm_inference_energy = (energy_info['post_plm_inference'] - energy_info['pre_plm_inference']) / 1000
    total_plm_inference_time = (time_info['post_plm_inference'] - time_info['pre_plm_inference'])

    sum_plm_inferences_energy = sum(plm_batch_inference_energy) / 1000

    # TOTAL PLM
    total_plm_energy = (plm_training_energy + total_plm_inference_energy)
    total_plm_time = (plm_training_time + total_plm_inference_time)

    # LLM INFERENCE
    avg_llm_batch_inference_energy = (
        sum(llm_batch_inference_energy) / len(llm_batch_inference_energy) / 1000
        if llm_batch_inference_energy else 0
    )
    avg_llm_pair_inference_energy = (
        sum(llm_pair_inference_energy) / len(llm_pair_inference_energy) / 1000
        if llm_pair_inference_energy else 0
    )
    avg_llm_inference_time = (sum(llm_pair_inference_time) / len(llm_pair_inference_time) if llm_pair_inference_time else 0)
    total_llm_inference_energy = (energy_info['post_llm_inference'] - energy_info['pre_llm_inference']) / 1000
    total_llm_inference_time = (time_info['post_llm_inference'] - time_info['pre_llm_inference'])

    sum_llm_inferences_energy = sum(llm_batch_inference_energy) / 1000

    sum_all_inferences_energy = total_sim_inference_energy + total_rf_inference_energy + sum_plm_inferences_energy + sum_llm_inferences_energy

    # SUMMARY DICTIONARY
    report = {
        # TOTAL
        "total energy (J)": total_energy,
        # "total_time_s": total_time,

        # SIM INFERENCE
        "avg sim inference energy (J)": avg_sim_inference_energy,
        "sum sim inferences energy (J)": total_sim_inference_energy,
        "total sim inference energy (J)": total_sim_inference_energy,

        # RF TRAINING
        "rf training energy (J)": rf_training_energy,

        # RF INFERENCE
        "avg rf inference energy (J)": avg_rf_inference_energy,
        "sum rf inferences energy (J)": total_rf_inference_energy,
        "total rf inference energy (J)": total_rf_inference_energy,

        # TOTAL RF
        "total rf energy (J)": total_rf_energy,

        # PLM TRAINING
        "plm training energy (J)": plm_training_energy,
        # "plm_training_time_s": plm_training_time,

        # PLM INFERENCE - AVERAGE
        "avg plm batch inference energy (J)": avg_plm_batch_inference_energy,
        "avg plm pair inference energy (J)": avg_plm_pair_inference_energy,
        # "avg_plm_batch_inference_time_s": avg_plm_batch_inference_time,

        # PLM INFERENCE - TOTAL
        "plm preprocessing energy (J)": plm_preprocessing_energy,
        "sum plm inferences energy (J)": sum_plm_inferences_energy,
        "total plm inference energy (J)": total_plm_inference_energy,
        # "total_plm_inference_time_s": total_plm_inference_time,

        # TOTAL PLM
        "total plm energy (J)": total_plm_energy,
        # "total_plm_time_s": total_plm_time,

        # LLM INFERENCE - AVERAGE
        "avg llm batch inference energy (J)": avg_llm_batch_inference_energy,
        "avg llm pair inference energy (J)": avg_llm_pair_inference_energy,
        "avg llm inference energy (J)": avg_llm_pair_inference_energy,
        # "avg_llm_inference_time_s": avg_llm_inference_time,

        # LLM INFERENCE - TOTAL
        "sum llm inferences energy (J)": sum_llm_inferences_energy,
        "total llm inference energy (J)": total_llm_inference_energy,
        # "total_llm_inference_time_s": total_llm_inference_time,

        # TOTAL INFERENCE
        "sum all inferences energy (J)": sum_all_inferences_energy,
    }

    validation_energy = validation_energy or {}
    for model, measurements in validation_energy.items():
        report[f"validation {model} total inference energy (J)"] = measurements["total_energy_j"]
        report[f"avg validation {model} pair inference energy (J)"] = measurements["avg_energy_per_pair_j"]
        for class_name in ("corner", "non_corner"):
            class_measurements = measurements.get(class_name)
            if isinstance(class_measurements, dict):
                class_label = "corner" if class_name == "corner" else "non-corner"
                report[f"validation {model} {class_label} total inference energy (J)"] = class_measurements["total_energy_j"]
                report[f"avg validation {model} {class_label} pair inference energy (J)"] = class_measurements["avg_energy_per_pair_j"]

    # PRINT READABLE SUMMARY
    print("\n================ ENERGY SUMMARY ================")

    print("\nTOTAL")
    print(f"  Energy: {total_energy:.3f} J")
    print(f"  Sum Inferences: {sum_all_inferences_energy:.3f} J")

    print("\nSIM")
    print("  Inference - Average")
    print(f"    Energy: {avg_sim_inference_energy:.3f} J")

    print("  Inference - Total")
    print(f"    Energy: {total_sim_inference_energy:.3f} J")

    print("\nRF")
    print("  Training")
    print(f"    Energy: {rf_training_energy:.3f} J")

    print("  Inference - Average")
    print(f"    Energy: {avg_rf_inference_energy:.3f} J")

    print("  Inference - Total")
    print(f"    Energy: {total_rf_inference_energy:.3f} J")

    print("  Total RF (Training + Inference)")
    print(f"    Energy: {total_rf_energy:.3f} J")

    print("\nPLM")
    print("  Training")
    print(f"    Energy: {plm_training_energy:.3f} J")

    print("  Inference - Average")
    print(f"    Energy: {avg_plm_batch_inference_energy:.3f} J")

    print("  Inference - Total")
    print(f"    Energy: {total_plm_inference_energy:.3f} J")

    print("  Total PLM (Training + Inference)")
    print(f"    Energy: {total_plm_energy:.3f} J")

    print("\nLLM")
    print("  Inference - Average")
    print(f"    Batch energy: {avg_llm_batch_inference_energy:.3f} J")
    print(f"    Pair energy:  {avg_llm_pair_inference_energy:.3f} J")

    print("  Inference - Total")
    print(f"    Energy: {total_llm_inference_energy:.3f} J")

    if validation_energy:
        print("\nVALIDATION INFERENCE")
        for model, measurements in validation_energy.items():
            print(f"  {model.upper()} total: {measurements['total_energy_j']:.3f} J")
            print(
                f"  {model.upper()} average per pair: "
                f"{measurements['avg_energy_per_pair_j']:.6f} J"
            )
            for class_name in ("corner", "non_corner"):
                class_measurements = measurements.get(class_name)
                if isinstance(class_measurements, dict):
                    class_label = "corner" if class_name == "corner" else "non-corner"
                    print(f"  {model.upper()} {class_label} total: "f"{class_measurements['total_energy_j']:.3f} J")
                    print(f"  {model.upper()} {class_label} average per pair: "f"{class_measurements['avg_energy_per_pair_j']:.6f} J")

    print("=================================================\n")

    # WRITE CSV
    with open("energy_report.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])

        for metric, value in report.items():
            writer.writerow([metric, value])

    print("Energy report written to energy_report.csv")
    return report