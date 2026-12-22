# Data Documentation

## Overview

This repository contains two distinct retail-data pathways:

1. a real-world M5 retail dataset acquired from Kaggle; and
2. a deterministic synthetic retail dataset used in the controlled experimental evaluation reported by the current study.

These two data pathways serve different purposes and should not be interpreted as the same dataset. The M5 pathway provides infrastructure for working with real-world retail data, whereas the synthetic dataset provides a controlled and reproducible environment for evaluating the implemented multi-agent architecture.

## 1. M5 Retail Dataset

The repository contains a local copy of the M5 retail forecasting dataset acquired from Kaggle.

The raw dataset is stored locally under:

    data/raw/m5/

The following M5 files are available in the local research environment:

    calendar.csv
    sales_train_validation.csv
    sell_prices.csv

These files contain real-world retail sales, calendar, and selling-price information associated with the M5 forecasting dataset.

Because the raw dataset files are large and originate from an external data source, they are excluded from the public Git repository through `.gitignore`. Users wishing to reproduce work involving the M5 pathway should obtain the dataset separately from its original distribution source.

### M5 Preparation Pipeline

The repository contains code for preparing M5 data for downstream retail-analysis tasks.

The principal M5 preparation module is:

    src/data/m5_preparer.py

The `M5Preparer` class supports three principal transformations:

- conversion of the M5 wide-format sales data into long format;
- enrichment of sales observations with calendar information; and
- enrichment of sales observations with selling-price information.

The sales data are transformed using the M5 identifier fields:

    id
    item_id
    dept_id
    cat_id
    store_id
    state_id

Daily sales columns such as `d_1`, `d_2`, and subsequent day identifiers are transformed into longitudinal observations.

Calendar information is joined using the M5 `d` identifier.

Selling-price information is joined using:

    store_id
    item_id
    wm_yr_wk

The repository also contains supporting data modules, including:

    src/data/m5_profiler.py
    src/data/dataset_preparer.py

The generic `DatasetPreparer` loads retail CSV data, applies the project's standard preprocessing pipeline, and returns the canonical retail dataset representation used by downstream components.

## 2. Controlled Experimental Dataset

The experiments associated with the current architectural evaluation use the dataset:

    experiments/data/retail_demand.csv

The experimental runners explicitly load this file rather than directly loading the raw M5 files.

The dataset is reproducible using:

    experiments/data/generate_dataset.py

The generator uses a fixed random seed:

    RANDOM_SEED = 42

The default generation configuration consists of:

- 365 days;
- 10 synthetic stock-keeping units (SKUs);
- 3,650 observations; and
- four variables: `date`, `sku`, `price`, and `demand`.

The generated dataset covers the period from 1 January 2024 to 30 December 2024.

The SKUs are identified as:

    SKU-001
    SKU-002
    ...
    SKU-010

Each SKU is assigned a baseline demand level, trend parameter, seasonal amplitude, and selling price.

Daily demand is generated using a combination of:

- baseline demand;
- weekly seasonality;
- a gradual trend component; and
- Gaussian random noise.

Negative demand values are prevented by constraining generated demand to a minimum of zero.

The fixed random seed makes the data-generation process deterministic and supports reproducibility of the controlled experiments.

## 3. Verification of the Experimental Dataset

The current experimental dataset contains:

    3,650 observations

The first observation is:

    date: 2024-01-01
    sku: SKU-001
    price: 72.76
    demand: 23

The final observation is:

    date: 2024-12-30
    sku: SKU-010
    price: 16.73
    demand: 74

The SHA-256 checksum of the current experimental dataset is:

    DB32DC04EB40622C795A4382EF0AE7E827FF7A9D887554570ACBF203E73CCD55

The observations in `experiments/data/retail_demand.csv` were verified against the deterministic generation procedure implemented in `experiments/data/generate_dataset.py` using random seed 42. The generated and stored datasets contained no row-level mismatches.

This checksum can therefore be used to verify that the same experimental dataset is being used in a reproduced experiment.

## 4. Regenerating the Experimental Dataset

From the project root directory, the controlled experimental dataset can be regenerated with:

    python -m experiments.data.generate_dataset

This command generates:

    experiments/data/retail_demand.csv

Because the generator uses the fixed random seed of 42 by default, running it under the documented environment should reproduce the controlled experimental dataset.

After regeneration, the SHA-256 checksum can be verified in Windows PowerShell using:

    Get-FileHash .\experiments\data\retail_demand.csv -Algorithm SHA256

The expected checksum for the dataset used in the current experiments is:

    DB32DC04EB40622C795A4382EF0AE7E827FF7A9D887554570ACBF203E73CCD55

## 5. Use of Data in the Current Experiments

The controlled experimental dataset is used by the project's experimental runners, including the forecasting, architectural, governance, coordination, resilience, robustness, resource-constraint, scenario, five-agent, and topology-resilience experiments.

Examples of experimental components that consume `experiments/data/retail_demand.csv` include:

    experiments/baseline/run_baseline.py
    experiments/ablation/run_ablation.py
    experiments/coordination/run_coordination.py
    experiments/governance/run_governance.py
    experiments/resilience/run_resilience.py
    experiments/resource_constraints/run_resource_constraints.py
    experiments/multi_agent/run_multi_agent.py
    experiments/single_agent/run_single_agent.py
    experiments/scenarios/run_scenarios.py
    experiments/runners/run_forecasting_comparison.py
    experiments/runners/run_ml_experiment.py
    experiments/runners/run_robustness_experiment.py
    experiments/runners/run_five_agent_scenarios.py
    experiments/runners/run_five_agent_comparison.py
    experiments/runners/run_topology_resilience_experiment.py

Consequently, the locked experimental results produced by these runners should be interpreted as results from a controlled synthetic retail environment.

They should not be described as direct empirical results obtained from the raw M5 observations or from live South African SMME retail operations.

## 6. Experimental Purpose

The synthetic retail dataset was used to provide a controlled environment in which architectural behaviour could be evaluated systematically.

The experimental design supports evaluation of:

- demand forecasting performance;
- inventory replenishment decisions;
- procurement decisions;
- pricing responses;
- customer-engagement responses;
- inter-agent coordination;
- governance and human-approval mechanisms;
- resilience under simulated failures;
- architectural ablation;
- five-agent capability conformance;
- scenario robustness;
- matched architectural comparisons; and
- multi-agent versus single-agent recovery and recomputation behaviour.

The controlled design allows architectural configurations to be exposed to matched experimental conditions and supports reproducible comparison across configurations.

## 7. Relationship Between the M5 and Synthetic Data Pathways

The presence of the M5 dataset and its preparation pipeline should be distinguished from the dataset used to generate the current locked experimental results.

The repository contains infrastructure for real-world M5 retail-data processing. However, the current experimental runners use the deterministic synthetic dataset located at:

    experiments/data/retail_demand.csv

Therefore:

- the M5 dataset represents the project's real-world retail-data pathway;
- the synthetic dataset represents the controlled experimental pathway used for the current architectural evaluation; and
- the current Paper 5 experimental results should not be attributed directly to the M5 dataset.

This separation is intentional in the documentation so that the provenance of the reported experimental evidence remains transparent and reproducible.

## 8. Scope and Limitations

The controlled experimental dataset enables repeatable technical evaluation of the architecture but does not reproduce the full complexity of an operational retail environment.

The current experiments therefore provide evidence concerning the technical behaviour, coordination, governance, resilience, and comparative capabilities of the implemented architecture under controlled conditions.

They do not, by themselves, establish effectiveness in live South African SMME retail environments.

Contextual evaluation involving South African SMME retailers, including owner-manager interaction, usability, trust, task-technology fit, organisational constraints, and operational adoption, is outside the scope of the current controlled experimental evaluation and is reserved for subsequent research.

The M5 pathway provides an additional basis for future evaluation using externally sourced real-world retail data.

## 9. Reproducibility

For reproduction of the controlled experiments, users should:

1. clone the repository;
2. create a Python virtual environment;
3. install the documented dependencies;
4. regenerate or use the supplied controlled experimental dataset;
5. verify the dataset checksum;
6. execute the relevant experimental runners; and
7. compare the generated outputs with the documented experimental results.

The exact Python environment used during development is recorded in:

    requirements-lock.txt

The principal project dependencies are documented separately in:

    requirements.txt

The synthetic experimental dataset can be regenerated without downloading the M5 dataset.

The raw M5 data are required only for experiments that explicitly use the M5 real-world-data pathway.

## 10. Data Provenance Summary

| Data resource | Type | Location | Used for current locked experiments |
| --- | --- | --- | --- |
| M5 sales data | Real-world retail data | `data/raw/m5/sales_train_validation.csv` | No |
| M5 calendar data | Real-world calendar data | `data/raw/m5/calendar.csv` | No |
| M5 selling prices | Real-world retail price data | `data/raw/m5/sell_prices.csv` | No |
| Controlled retail demand data | Deterministic synthetic data | `experiments/data/retail_demand.csv` | Yes |
| Synthetic data generator | Reproducibility code | `experiments/data/generate_dataset.py` | Yes |

## Associated Research

The controlled experimental data documented here support the experimental evaluation reported in the associated manuscript:

**Experimental Evaluation of a Governed Multi-Agent Architecture for Integrated Retail Operations**

## Author

Peter Olujimi
## Enhanced M5 Real-World Evaluation Pathway

The preceding description of synthetic-only experiments
applies to the original v1.0.0 research release.

The enhanced research branch introduces a real-world
retail sales evaluation pathway using the M5 dataset.

### Sampling and Preparation

- Selection seed: 42
- Selected product-store series: 10
- One eligible series per store
- Minimum positive-sales training days: 28
- Observation window: 2015-04-26 to 2016-04-24
- Total observations: 3,650

| Partition | Days per series | Total observations |
|---|---:|---:|
| Training | 255 | 2,550 |
| Validation | 54 | 540 |
| Testing | 56 | 560 |

Series selection uses training observations exclusively.
Validation and test outcomes do not influence selection.

The preparation pipeline retains all zero-sales
observations and joins weekly selling prices using
store, product and week identifiers.

The prepared dataset contains observed unit sales,
not independently measured customer demand.

No missing selling prices were identified in the
selected experimental sample.

### Data Integrity

Raw sales SHA-256:
f368e66ed1dbecb48b2cc8fc589bf68b3deddbbb36bf5c88b4d6d0a09b9b6724

Raw calendar SHA-256:
d12b5914ef03e66649adf5dd9e996e6602251c22b7a6af8f1f7e3aa12f8860f5

Raw selling prices SHA-256:
9da3ad1f8b8ccacdbdc70612191dd375ec24a4ac6625c24b75b3bc60b0bed2ef

Prepared dataset SHA-256 in the validated local environment:
99869390d4fb96c5d45cc1c66419f4aba94fdef222e49b1197b50755415a789b

### Reproduction

    python -m experiments.data.m5_sampling
    python -m experiments.data.m5_preparation

Raw files, prepared observations and sampling manifests
remain local and are excluded from Git tracking.

The selected sample is not intended to reproduce the
full M5 forecasting competition or establish general
representativeness of retail operations.

### Reference

Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2022).
The M5 competition: Background, organization, and
implementation. International Journal of Forecasting,
38(4), 1325-1336.

https://doi.org/10.1016/j.ijforecast.2021.07.007

