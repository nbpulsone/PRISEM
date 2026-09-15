# PRISEM: Partitioning Resources for Intelligent Scalable Entity Matching
Code repository for the paper _Partitioning Resources for Intelligent Scalable Entity Matching_.

Entity Matching (EM), the task of determining whether two records refer to the same real-world entity, is a fundamental operation in data integration. Over time, EM techniques have evolved from similarity-based approaches to increasingly powerful methods based on Pretrained Language Models (PLMs) and, more recently, Large Language Models (LLMs). While these advances have improved matching performance, they have also introduced substantial differences in inference cost, creating challenges for practitioners operating under limited computational and financial resources. TO address this, we introduce **PRISEM**, a framework for budget-aware multi-method EM that allocates matching workloads across diverse EM agents with different cost-performance characteristics.

This work builds on the [DITTO](https://github.com/megagonlabs/ditto/tree/master) pipeline for fine-tuning a PLM for EM, utilizing its contained datasets. See the [data](data) folder for details.

![prisem_system.png](prisem_system.png)

## Requirements
* Python 3.7.13 

* Torch 2.8.0

* The full list of dependencies can be found in [requirements_prisem.txt](requirements_prisem.txt).

## Quick Start
To run an allocation:
`./run_prisem.sh <dataset> <budget> <allocation_method>`

For example:
`./run_prisem.sh wdc_all_medium 10000 confidence`

The costs assigned to each method is the same as those described in the paper (Sim=0, RF=1, DITTO=2, Jellyfish=3). These can be modified in [run_prisem.sh](run_prisem.sh).

See [configs.json](configs.json) for the full list of available datasets to run.
