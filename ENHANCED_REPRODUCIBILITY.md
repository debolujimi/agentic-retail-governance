# Enhanced Experimental Reproducibility Guide

## 1. Project Information

- Project: Agentic Retail Governance
- Author: Peter Olujimi
- Associated manuscript: Experimental Evaluation of a Governed Multi-Agent Architecture for Integrated Retail Operations
- Repository: https://github.com/debolujimi/agentic-retail-governance
- Original release: v1.0.0
- Original baseline commit: a0558a8
- Enhanced experimental implementation commit: 7aae6a4
- Enhanced research branch: research/paper5-enhanced-evaluation

## 2. Research Scope

This repository provides an independent research implementation
for the controlled experimental evaluation of a governed
multi-agent architecture for integrated retail operations.

The architecture comprises five specialised operational agents:

1. Demand Sensing Agent
2. Inventory Management Agent
3. Procurement Agent
4. Pricing Agent
5. Customer Engagement Agent

The enhanced evaluation investigates forecasting performance,
enforceable governance, bounded failure recovery, and the
independent contributions of architectural decomposition
and recovery policy.

The repository is separate from the operational artefact
development workspace used for subsequent contextual evaluation.

## 3. Original and Enhanced Evaluation

The original v1.0.0 release remains preserved for historical
traceability.

The enhanced evaluation introduces:

- Corrected forecasting alignment.
- Matched rolling one-step-ahead forecasting.
- Validation-based Random Forest model selection.
- Real-world M5 retail sales evaluation.
- Metrics suitable for intermittent sales.
- Training-only dataset sampling.
- Executable LangGraph approval controls.
- Bounded stage-local recovery.
- Functionally equivalent architectural baselines.
- Factorial architecture and recovery-policy evaluation.
- Matched statistical analysis.
- Publication outputs with source-integrity verification.

The enhanced results supersede the original experimental
findings for the revised manuscript.

## 4. Environment Setup

The enhanced implementation was validated using Python 3.11.9
on Windows.

Clone the enhanced research branch into a separate workspace:

```bash
git clone --branch research/paper5-enhanced-evaluation https://github.com/debolujimi/agentic-retail-governance.git agentic-retail-governance-enhanced
cd agentic-retail-governance-enhanced
```

For reproduction of a published release, check out its
corresponding Git tag or commit.

Create a virtual environment.

### Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Linux and macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the independently validated dependency snapshot:

```bash
python -m pip install -r requirements-baseline.txt
python -m pip check
```

The requirements-baseline.txt file records the package versions
installed during independent baseline validation.

The requirements.txt file contains the pinned direct dependencies.

The original requirements-lock.txt is retained for historical
traceability.

Exact numerical and byte-level reproduction across different
operating systems is not guaranteed.

## 5. Experimental Datasets

### 5.1 Synthetic Retail Dataset

The controlled synthetic dataset is included in the repository:

    experiments/data/retail_demand.csv

It contains 3,650 daily observations across ten SKUs.

The committed dataset should be retained when reproducing
the enhanced evaluation.

### 5.2 M5 Retail Sales Dataset

The enhanced evaluation also uses observations from the
M5 Forecasting competition dataset.

Dataset source:

https://www.kaggle.com/competitions/m5-forecasting-accuracy

Obtain the dataset independently and place the following
files in data/raw/m5/:

    calendar.csv
    sales_train_validation.csv
    sell_prices.csv

Raw M5 files are not distributed through this repository.

Raw and processed M5 data remain excluded from Git tracking.

The original data checksums and sampling methodology
are documented in DATA.md.

Generate the reproducible M5 sample:

```bash
python -m experiments.data.m5_sampling
python -m experiments.data.m5_preparation
```

The sampling procedure selects ten product-store series,
with one eligible series per store, using training
observations exclusively.

The prepared dataset contains 3,650 observations.

## 6. Forecasting Evaluation Protocol

Each dataset contains ten series and 365 observations per series.

| Partition | Observations per series | Total per dataset |
|---|---:|---:|
| Training | 255 | 2550 |
| Validation | 54 | 540 |
| Testing | 56 | 560 |

The forecasting models are:

- Naive
- Moving average
- Seasonal naive
- Random Forest

All models are evaluated using matched rolling
one-step-ahead forecast origins.

Random Forest complexity is selected using validation data.

The reported metrics include MAE, RMSE, MASE,
WAPE and positive-sales-only MAPE.

Each model generates 560 test predictions per dataset.

The two datasets produce 4,480 individual test forecasts
across the four forecasting models.

## 7. Reproducing the Synthetic Experiments

Execute the following commands from the repository root
in the specified order.

### Forecasting

```bash
python -m experiments.runners.run_enhanced_forecasting --dataset synthetic
```

### Operational environments

```bash
python -m experiments.data.operational_environments --dataset synthetic
```

### Governance

```bash
python -m experiments.runners.run_enhanced_governance --dataset threshold
python -m experiments.runners.run_enhanced_governance --dataset synthetic
```

### Architecture and resilience

```bash
python -m experiments.runners.run_enhanced_topology --dataset synthetic
```

### Statistical analysis

```bash
python -m experiments.runners.run_enhanced_statistics --dataset synthetic
```

### Publication tables and figures

```bash
python -m experiments.reports.generate_enhanced_tables --dataset synthetic
python -m experiments.reports.generate_enhanced_figures --dataset synthetic
```

## 8. Reproducing the M5 Experiments

Complete the M5 acquisition, sampling and preparation
procedures in Section 5 before executing these commands.

```bash
python -m experiments.runners.run_enhanced_forecasting --dataset m5

python -m experiments.data.operational_environments --dataset m5

python -m experiments.runners.run_enhanced_governance --dataset m5

python -m experiments.runners.run_enhanced_topology --dataset m5

python -m experiments.runners.run_enhanced_statistics --dataset m5
```

## 9. Combined Publication Outputs

After completing the synthetic and M5 experiments,
generate the combined publication package:

```bash
python -m experiments.reports.generate_enhanced_tables --dataset both

python -m experiments.reports.generate_enhanced_figures --dataset both
```

Combined results are saved locally in:

    data/processed/m5/publication/combined/

Publication figures are saved in:

    data/processed/m5/publication/combined/figures/

The generated package contains:

- Six main publication tables.
- Four supplementary tables.
- Five publication figures in PNG and PDF formats.
- Publication integrity manifests.

The combined outputs are not tracked in Git because
they incorporate results derived from the external M5
dataset.

## 10. Experimental Design and Expected Observations

| Experimental component | Synthetic | M5 |
|---|---:|---:|
| Retail observations | 3650 | 3650 |
| Forecast test predictions | 2240 | 2240 |
| Operational scenario environments | 3360 | 3360 |
| Governance observations | 11200 | 7104 |
| Matched topology environments | 480 | 480 |
| Factorial topology observations | 21120 | 21120 |

The architecture and resilience experiment contains
42,240 observations across the two datasets.

It compares two architectural configurations:

- Five-agent architecture.
- Functionally equivalent single-agent architecture.

Both configurations are evaluated under:

- Stage-local recovery.
- Full-restart recovery.

Failure conditions include no failure, transient failure
and persistent failure at each operational stage.

## 11. Expected Principal Findings

### 11.1 Forecasting

| Dataset | Best-performing model by mean MASE | Mean MAE | Mean MASE |
|---|---|---:|---:|
| Synthetic | Random Forest | 5.920660 | 0.979758 |
| M5 | Moving average | 1.086990 | 0.943931 |

Forecasting performance is dataset-dependent.

The results do not establish universal superiority
of machine-learning forecasting.

### 11.2 Governance

| Dataset | Approval-required environments | Violations with governance disabled | Violations with governance enforced |
|---|---:|---:|---:|
| Synthetic | 2240 | 2240 | 0 |
| M5 | 192 | 192 | 0 |

The enforced workflow prevents sensitive releases
without the required approval in the evaluated conditions.

Approval and rejection decisions are simulated.

### 11.3 Architecture and Resilience

Under transient failures, stage-local recovery requires
an average of five agent-function calls, compared with
seven under full-restart recovery.

Under persistent failures, the corresponding averages
are two and four agent-function calls.

Both architectural configurations achieve the same
recomputation outcomes when operating under the same
recovery policy.

Consequently, the reduction in repeated computation
is attributable to the recovery policy rather than
architectural decomposition alone.

Architectural decomposition produces different graph-node
invocation counts, which are not direct measurements of
execution time, energy consumption or financial cost.

## 12. Statistical Reporting

Forecasting comparisons use matched series-level effects
and bootstrap confidence intervals.

Governance comparisons use matched environments and
percentage-point differences.

Architecture and resilience comparisons distinguish
recovery-policy effects, architecture effects and
their interaction.

Results are interpreted within the controlled experimental
design rather than as population-level causal estimates.

## 13. Automated Validation

Execute the experimental test suite:

```bash
python -m pytest -q tests/experiments
```

Execute the complete repository test suite:

```bash
python -m pytest -q
```

Validation recorded on 23 December 2026:

- Experimental test suite: 530 passed.
- Complete test suite: 904 passed.

An intermittent scikit-learn parallel-execution warning
was observed in the legacy ML experiment tests.

The warning did not cause test failures.

Automated tests validate the implemented functionality
but do not establish effectiveness in deployed retail
environments.

## 14. Experimental Integrity

The enhanced pipeline uses:

- Fixed random seeds where applicable.
- Matched experimental environments.
- Chronological forecasting partitions.
- Training-only M5 sampling.
- Input and output checksums.
- Verified experimental manifests.
- Automated structural validation.
- Version-controlled experimental implementations.

Regeneration should preferably be performed in a separate
workspace to avoid overwriting the preserved research outputs.

Numerical results should be compared using appropriate
floating-point tolerances.

## 15. Limitations

The M5 dataset contains observed retail sales rather than
independently measured unconstrained customer demand.

Inventory conditions, operational disruptions and approval
decisions are simulated.

The selected M5 sample does not represent all products,
stores or retail environments.

The experiments do not establish actual profitability,
deployment reliability, resource consumption, user
acceptance or effectiveness among South African SMMEs.

Contextual evaluation involving retail owner-managers
and other stakeholders is reserved for subsequent research.

## 16. Additional Documentation

- README.md: Current repository overview.
- DATA.md: Dataset provenance and preparation.
- REPRODUCIBILITY.md: Original experimental reproducibility guide.
- CITATION.cff: Software citation metadata.
- LICENSE: Software licence.