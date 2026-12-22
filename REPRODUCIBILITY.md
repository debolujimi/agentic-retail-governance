# Reproducibility Guide

This document provides instructions for reproducing the computational experiments, evaluation outputs, publication tables, figures, and automated tests associated with this repository.

## 1. Repository

**Project:** Agentic Retail
**Associated manuscript:** *Experimental Evaluation of a Governed Multi-Agent Architecture for Integrated Retail Operations*
**Repository:** https://github.com/debolujimi/agentic-retail-governance
**Author:** Peter Olujimi

The repository implements and experimentally evaluates a governed multi-agent architecture for integrated retail operations under controlled experimental conditions.

---

## 2. Experimental Scope

The repository evaluates a retail-oriented agentic AI architecture comprising specialised agents for:

- demand sensing and forecasting;
- inventory management;
- procurement;
- pricing; and
- customer engagement.

The experimental framework additionally evaluates architectural coordination, governance, resilience, operational robustness, agent ablations, and topology-specific recovery behaviour.

The repository supports the experimental evaluation reported in the associated manuscript.

Contextual evaluation involving South African SMME retailers, including usability, trust, task--technology fit, and owner-manager interaction, is outside the scope of this repository and is reserved for subsequent research.

---

## 3. Software Requirements

The project was developed using Python 3.11.

A clean Python virtual environment is recommended.

Clone the repository:

```bash
git clone https://github.com/debolujimi/agentic-retail-governance.git
cd agentic-retail-governance
```

Create a virtual environment:

### Windows

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the core project dependencies:

```bash
python -m pip install -r requirements.txt
```

For exact environment replication, the repository also provides:

```text
requirements-lock.txt
```

which records the complete dependency environment used during the final reproducibility preparation.

---

## 4. Experimental Dataset

The controlled experiments use:

```text
experiments/data/retail_demand.csv
```

The experimental dataset contains:

- 3,650 observations;
- 10 SKUs;
- 365 daily observations per SKU;
- dates covering 1 January 2024 to 30 December 2024; and
- the variables `date`, `sku`, `price`, and `demand`.

The committed experimental dataset has SHA-256 checksum:

```text
DB32DC04EB40622C795A4382EF0AE7E827FF7A9D887554570ACBF203E73CCD55
```

The dataset can be regenerated deterministically using:

```bash
python -m experiments.data.generate_dataset
```

The generator uses random seed:

```text
42
```

Detailed information on dataset provenance, the M5/Kaggle source-data layer, and the distinction between the raw-data pipeline and the controlled experimental dataset is provided in:

```text
DATA.md
```

---

## 5. Running the Automated Test Suite

Run the complete test suite from the repository root:

```bash
python -m pytest -q
```

At the time of the reproducibility release, the complete suite contains:

```text
593 tests
```

The same suite is executed automatically through GitHub Actions on a clean Ubuntu environment using Python 3.11.

A successful GitHub Actions run therefore provides an independent check that the repository can be installed and tested outside the original Windows development environment.

---

## 6. Core Experimental Workflows

The repository contains separate experimental runners for the major evaluation components.

### Forecasting comparison

```bash
python -m experiments.runners.run_forecasting_comparison
```

### Machine-learning experiment

```bash
python -m experiments.runners.run_ml_experiment
```

### Robustness experiment

```bash
python -m experiments.runners.run_robustness_experiment
```

### Five-agent scenario experiment

```bash
python -m experiments.runners.run_five_agent_scenarios
```

### Five-agent architecture comparison

```bash
python -m experiments.runners.run_five_agent_comparison
```

### Topology resilience experiment

```bash
python -m experiments.runners.run_topology_resilience_experiment
```

Additional experimental modules are available under:

```text
experiments/
```

including baseline, single-agent, multi-agent, coordination, governance, resilience, resource-constraint, scenario, and ablation evaluations.

---

## 7. Five-Agent Architecture Evaluation

The final architecture evaluated in the manuscript contains five specialised retail agents:

1. Demand Sensing Agent
2. Inventory Management Agent
3. Procurement Agent
4. Pricing Agent
5. Customer Engagement Agent

The architecture comparison evaluates the full five-agent configuration against reduced architectural configurations, including:

- no-pricing configuration;
- no-customer-engagement configuration;
- three-agent core; and
- single-agent configuration.

The experiments evaluate capability conformance and operational behaviour across multiple retail scenarios.

---

## 8. Topology Resilience Evaluation

The topology resilience experiment compares:

```text
THREE_AGENT_CORE
```

with:

```text
SINGLE_AGENT
```

under matched experimental environments.

The experiment evaluates failures occurring at:

- no-failure baseline;
- demand stage;
- inventory stage; and
- procurement stage.

The final experiment uses:

- 2 topologies;
- 6 scenarios;
- 10 SKUs;
- 4 failure stages;
- 100 replications;
- 24,000 matched environments; and
- 48,000 observations.

Common-random-number pairing is used to maintain matched experimental conditions between the compared architectures.

---

## 9. Publication Outputs

Publication-ready outputs are stored under:

```text
experiments/results/publication/
```

The repository contains the tables used to support the manuscript, including:

```text
table1_forecasting_performance.csv
table2_operational_ablation.csv
table3_robustness_by_scenario.csv
table4_matched_architecture_effects.csv
table5_five_agent_architecture_comparison.csv
table6_topology_resilience.csv
tableS1_resilience_scenario_effects.csv
tableS2_five_agent_scenario_conformance.csv
```

Publication figures are stored under:

```text
experiments/results/publication/figures/
```

and include:

```text
figure1_forecasting_performance.png
figure2_resilience_effect_by_scenario.png
figure3_governance_violations.png
figure4_architecture_effects_forest.png
figure5_five_agent_capability_conformance.png
figure6_topology_recomputation_cost.png
```

---

## 10. Regenerating Publication Tables and Figures

Publication table-generation code is located in:

```text
experiments/reports/generate_tables.py
```

Publication figure-generation code is located in:

```text
experiments/reports/generate_figures.py
```

These modules derive the manuscript-facing outputs from the experimental results rather than requiring manual transcription of results.

Before regenerating publication outputs, the relevant experimental runners should be executed so that their source result files are current.

---

## 11. Reproducibility Sequence

For a clean reproduction of the computational evaluation, the recommended sequence is:

```text
1. Clone the repository.
2. Create and activate a Python 3.11 virtual environment.
3. Install requirements.txt.
4. Verify or regenerate experiments/data/retail_demand.csv.
5. Run the relevant experimental runners.
6. Regenerate publication tables.
7. Regenerate publication figures.
8. Run python -m pytest -q.
9. Compare generated outputs with experiments/results/publication/.
```

For exact dependency replication, `requirements-lock.txt` may be used instead of the minimal dependency specification.

---

## 12. Continuous Integration

The repository uses GitHub Actions for automated reproducibility testing.

The workflow is defined in:

```text
.github/workflows/tests.yml
```

For pushes and pull requests targeting `main`, GitHub Actions:

1. checks out the repository;
2. provisions Python 3.11;
3. upgrades pip;
4. installs `requirements.txt`; and
5. executes the complete pytest suite.

This provides an independent Linux-based validation environment in addition to the original development environment.

---

## 13. Reproducibility Notes

Random seeds are fixed where required by the controlled experimental design.

The committed experimental outputs are retained to support traceability between:

```text
experimental implementation
        â†“
raw experimental outputs
        â†“
aggregated results
        â†“
publication tables and figures
        â†“
reported manuscript findings
```

Raw external datasets that are subject to third-party distribution conditions are not intended to be redistributed through this repository.

See `DATA.md` for the complete data-provenance documentation.

---

## 14. Citation

If this repository contributes to research or software development, please cite the associated software using:

```text
CITATION.cff
```

The associated manuscript is:

**Peter Olujimi. _Experimental Evaluation of a Governed Multi-Agent Architecture for Integrated Retail Operations_.**

Publication metadata can be updated once the manuscript receives its final bibliographic details or DOI.

---

## 15. Licence

The source code is distributed under the MIT License.

See:

```text
LICENSE
```

for the full licence terms.

## Independent Repository Baseline

This repository was established as an independent research
workspace on 22 December 2026.

- Original release: v1.0.0
- Original baseline commit: a0558a8
- Python version: 3.11.9
- Validation platform: Windows
- Automated test results: 593 passed
- Dependency consistency: No broken requirements found

The original requirements-lock.txt is retained for historical
traceability.

The requirements-baseline.txt file records the exact installed
Python package versions used during the independent baseline
validation.

To install this baseline environment, execute:

    python -m pip install -r requirements-baseline.txt

The original v1.0.0 release is preserved unchanged.
Subsequent methodological enhancements will be versioned
separately.

The M5 dataset files are maintained locally and excluded from
Git tracking. The M5 dataset was not used to generate the
original v1.0.0 experimental results.
