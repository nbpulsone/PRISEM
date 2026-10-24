import pynvml
import csv

pynvml.nvmlInit()
dev_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
energy_info = {'start': 0, 'post_rf_training': 0, 'post_plm_training': 0, 'pre_plm_inference': 0, 'post_plm_preprocessing': 0, 'post_plm_inference': 0, 'pre_llm_inference': 0, 'post_llm_inference': 0, 'post_inference': 0}
time_info = {'start': 0, 'post_rf_training': 0, 'post_plm_training': 0, 'pre_plm_inference': 0, 'post_plm_preprocessing': 0, 'post_plm_inference': 0, 'pre_llm_inference': 0, 'post_llm_inference': 0, 'post_inference': 0}

plm_batch_inference_energy = []
plm_batch_inference_time = []
plm_batch_size = 0
llm_batch_inference_energy = []
llm_pair_inference_energy = []
llm_pair_inference_time = []

    # TOTAL
    # total energy
    # total time
    # total power

    # PLM
    # total plm training energy
    # total plm training time
    # total plm training power
    
    # avg plm inference energy
    # avg plm inference time
    # avg plm inference power
    # total plm inference energy
    # total plm inference time
    # total plm inference power

    # total plm energy (training + inference)
    # total plm time (training + inference)
    # total plm power (training + inference)

    # LLM
    # avg llm inference energy
    # avg llm inference time
    # avg llm inference power
    # total llm inference energy
    # total llm inference time
    # total llm inference power
    
def energy_summary():
    # TOTAL
    total_energy = (energy_info['post_inference'] - energy_info['start']) / 1000
    total_time = (time_info['post_inference'] - time_info['start'])
    total_power = total_energy / max(1, total_time)

    # PLM TRAINING
    plm_training_energy = (energy_info['post_plm_training'] - energy_info['start']) / 1000
    plm_training_time = (time_info['post_plm_training'] - time_info['start'])
    plm_training_power = (plm_training_energy / max(1, plm_training_time))

    # PLM INFERENCE
    plm_preprocessing_energy = (energy_info['post_plm_preprocessing'] - energy_info['pre_plm_inference']) / 1000
    avg_plm_batch_inference_energy = (sum(plm_batch_inference_energy) / len(plm_batch_inference_energy) / 1000 if plm_batch_inference_energy else 0)
    avg_plm_pair_inference_energy = (sum(plm_batch_inference_energy) / plm_batch_size / 1000 if plm_batch_inference_energy else 0)
    avg_plm_batch_inference_time = (sum(plm_batch_inference_time) / len(plm_batch_inference_time) if plm_batch_inference_time else 0)
    avg_plm_batch_inference_power = (avg_plm_batch_inference_energy / max(1, avg_plm_batch_inference_time))
    total_plm_inference_energy = (energy_info['post_plm_inference'] - energy_info['pre_plm_inference']) / 1000
    total_plm_inference_time = (time_info['post_plm_inference'] - time_info['pre_plm_inference'])
    total_plm_inference_power = (total_plm_inference_energy / max(1, total_plm_inference_time))

    sum_plm_inferences_energy = sum(plm_batch_inference_energy) / 1000

    # TOTAL PLM
    total_plm_energy = (plm_training_energy + total_plm_inference_energy)
    total_plm_time = (plm_training_time + total_plm_inference_time)
    total_plm_power = (total_plm_energy / max(1, total_plm_time))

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
    avg_llm_inference_power = (avg_llm_pair_inference_energy / max(1, avg_llm_inference_time))
    total_llm_inference_energy = (energy_info['post_llm_inference'] - energy_info['pre_llm_inference']) / 1000
    total_llm_inference_time = (time_info['post_llm_inference'] - time_info['pre_llm_inference'])
    total_llm_inference_power = (total_llm_inference_energy / max(1, total_llm_inference_time))

    sum_llm_inferences_energy = sum(llm_batch_inference_energy) / 1000

    # SUMMARY DICTIONARY
    report = {
        # TOTAL
        "total energy (J)": total_energy,
        # "total_time_s": total_time,
        # "total_power_W": total_power,

        # PLM TRAINING
        "plm training energy (J)": plm_training_energy,
        # "plm_training_time_s": plm_training_time,
        # "plm_training_power_W": plm_training_power,

        # PLM INFERENCE - AVERAGE
        "avg plm batch inference energy (J)": avg_plm_batch_inference_energy,
        "avg plm pair inference energy (J)": avg_plm_pair_inference_energy,
        # "avg_plm_batch_inference_time_s": avg_plm_batch_inference_time,
        # "avg_plm_batch_inference_power_W": avg_plm_batch_inference_power,

        # PLM INFERENCE - TOTAL
        "plm preprocessing energy (J)": plm_preprocessing_energy,
        "sum plm inferences energy (J)": sum_plm_inferences_energy,
        "total plm inference energy (J)": total_plm_inference_energy,
        # "total_plm_inference_time_s": total_plm_inference_time,
        # "total_plm_inference_power_W": total_plm_inference_power,

        # TOTAL PLM
        "total plm energy (J)": total_plm_energy,
        # "total_plm_time_s": total_plm_time,
        # "total_plm_power_W": total_plm_power,

        # LLM INFERENCE - AVERAGE
        "avg llm batch inference energy (J)": avg_llm_batch_inference_energy,
        "avg llm pair inference energy (J)": avg_llm_pair_inference_energy,
        # "avg_llm_inference_time_s": avg_llm_inference_time,
        # "avg_llm_inference_power_W": avg_llm_inference_power,

        # LLM INFERENCE - TOTAL
        "sum llm inferences energy (J)": sum_llm_inferences_energy,
        "total llm inference energy (J)": total_llm_inference_energy,
        # "total_llm_inference_time_s": total_llm_inference_time,
        # "total_llm_inference_power_W": total_llm_inference_power,
    }

    # PRINT READABLE SUMMARY
    print("\n================ ENERGY SUMMARY ================")

    print("\nTOTAL")
    print(f"  Energy: {total_energy:.3f} J")
    print(f"  Time:   {total_time:.3f} s")
    print(f"  Power:  {total_power:.3f} W")

    print("\nPLM")
    print("  Training")
    print(f"    Energy: {plm_training_energy:.3f} J")
    print(f"    Time:   {plm_training_time:.3f} s")
    print(f"    Power:  {plm_training_power:.3f} W")

    print("  Inference - Average")
    print(f"    Energy: {avg_plm_batch_inference_energy:.3f} J")
    print(f"    Time:   {avg_plm_batch_inference_time:.6f} s")
    print(f"    Power:  {avg_plm_batch_inference_power:.3f} W")

    print("  Inference - Total")
    print(f"    Energy: {total_plm_inference_energy:.3f} J")
    print(f"    Time:   {total_plm_inference_time:.3f} s")
    print(f"    Power:  {total_plm_inference_power:.3f} W")

    print("  Total PLM (Training + Inference)")
    print(f"    Energy: {total_plm_energy:.3f} J")
    print(f"    Time:   {total_plm_time:.3f} s")
    print(f"    Power:  {total_plm_power:.3f} W")

    print("\nLLM")
    print("  Inference - Average")
    print(f"    Batch energy: {avg_llm_batch_inference_energy:.3f} J")
    print(f"    Pair energy:  {avg_llm_pair_inference_energy:.3f} J")
    print(f"    Time:   {avg_llm_inference_time:.6f} s")
    print(f"    Power:  {avg_llm_inference_power:.3f} W")

    print("  Inference - Total")
    print(f"    Energy: {total_llm_inference_energy:.3f} J")
    print(f"    Time:   {total_llm_inference_time:.3f} s")
    print(f"    Power:  {total_llm_inference_power:.3f} W")

    print("=================================================\n")

    # WRITE CSV
    with open("energy_report.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])

        for metric, value in report.items():
            writer.writerow([metric, value])

    print("Energy report written to energy_report.csv")
    return report