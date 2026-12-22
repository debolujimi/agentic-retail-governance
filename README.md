# Experimental Evaluation of a Governed Multi-Agent Architecture for Integrated Retail Operations

[![Python Tests](https://github.com/debolujimi/agentic-retail-governance/actions/workflows/tests.yml/badge.svg?branch=research%2Fpaper5-enhanced-evaluation)](https://github.com/debolujimi/agentic-retail-governance/actions/workflows/tests.yml)

This repository contains the implementation and controlled
experimental evaluation of a governed multi-agent architecture
for integrated retail operations.

## System Architecture

The architecture comprises five specialised operational agents:

1. Demand Sensing Agent
2. Inventory Management Agent
3. Procurement Agent
4. Pricing Agent
5. Customer Engagement Agent

The agents are orchestrated through stateful LangGraph workflows,
incorporating governance enforcement, human approval,
decision tracing and bounded failure recovery.

## Research Objective

The research investigates the technical and operational behaviour
of a governed multi-agent architecture under controlled retail
operating conditions.

The enhanced experimental evaluation examines:

- Forecasting performance across synthetic and real-world datasets.
- Governance enforcement and approval-dependent release controls.
- Architectural decomposition and functionally equivalent baselines.
- Transient and persistent failure recovery.
- Matched architecture and recovery-policy effects.

## Experimental Datasets

Two datasets are used:

- A deterministic synthetic retail demand dataset.
- A reproducibly selected sample of the M5 retail sales dataset.

Each dataset contains ten time series and 3,650 daily observations.

The M5 dataset provides real-world observed retail sales.
Operational inventory conditions and failure scenarios are simulated.

Dataset provenance, acquisition and preparation procedures
are documented in [DATA.md](DATA.md).

## Key Experimental Results

### Forecasting Performance

| Dataset | Best model by mean MASE | Mean MAE | Mean MASE |
|---|---|---:|---:|
| Synthetic | Random Forest | 5.9207 | 0.9798 |
| M5 | Moving average | 1.0870 | 0.9439 |

Forecasting performance varies according to dataset characteristics.
Machine-learning forecasting does not demonstrate universal
superiority over conventional forecasting methods.

### Governance Enforcement

| Dataset | Approval-required environments | Violations without governance | Violations with governance |
|---|---:|---:|---:|
| Synthetic | 2240 | 2240 | 0 |
| M5 | 192 | 192 | 0 |

The evaluated governance mechanism prevents sensitive releases
without the required simulated approval.

### Architecture and Resilience

| Failure condition | Stage-local recovery | Full-restart recovery |
|---|---:|---:|
| No failure | 5 | 5 |
| Transient failure | 5 | 7 |
| Persistent failure | 2 | 4 |

Values represent mean agent-function calls.

The factorial evaluation demonstrates that reduced recomputation
is attributable to the recovery policy rather than architectural
decomposition alone.

Both functionally equivalent architectures achieve the same
recomputation outcomes under equivalent recovery policies.

## Experimental Scale

| Evaluation component | Combined observations |
|---|---:|
| Individual test forecasts | 4480 |
| Operational scenario environments | 6720 |
| Governance observations | 18304 |
| Factorial architecture and resilience observations | 42240 |

## Automated Validation

The enhanced implementation was validated on 23 December 2026.

- Experimental test suite: 530 passed.
- Complete repository test suite: 904 passed.

Validation was conducted using Python 3.11.9 on Windows.

GitHub Actions provides additional automated test execution
using Python 3.11 on Ubuntu.

## Installation

Clone the enhanced research branch:

```bash
git clone --branch research/paper5-enhanced-evaluation https://github.com/debolujimi/agentic-retail-governance.git
cd agentic-retail-governance
```

Create a Python 3.11 virtual environment.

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

Install the validated dependency snapshot:

```bash
python -m pip install -r requirements-baseline.txt
python -m pip check
```

## Running the Tests

```bash
python -m pytest -q
```

## Reproducing the Experiments

The complete enhanced experimental pipeline is documented in:

**[Enhanced Reproducibility Guide](ENHANCED_REPRODUCIBILITY.md)**

Additional documentation:

- [Dataset Documentation](DATA.md)
- [Original Reproducibility Guide](REPRODUCIBILITY.md)
- [Citation Metadata](CITATION.cff)

The original experimental baseline remains available under
the v1.0.0 Git tag.

## Repository Structure

```text
agentic-retail-governance/
├── .github/workflows/
├── experiments/
│   ├── data/
│   ├── metrics/
│   ├── models/
│   ├── reports/
│   ├── results/
│   │   └── enhanced/
│   ├── runners/
│   ├── simulation/
│   └── statistics/
├── src/
│   └── graph/
├── tests/
├── CITATION.cff
├── DATA.md
├── ENHANCED_REPRODUCIBILITY.md
├── LICENSE
├── README.md
├── REPRODUCIBILITY.md
├── requirements.txt
├── requirements-baseline.txt
└── requirements-lock.txt
```

## Research Scope and Limitations

This repository is an independent research implementation
dedicated to controlled technical and operational evaluation.

The findings do not establish effectiveness in deployed
retail environments, actual profitability or user acceptance.

Contextual evaluation involving South African SMME retailers,
including usability, trust, task–technology fit and owner-manager
interaction, is reserved for subsequent research.

## Associated Manuscript

**Experimental Evaluation of a Governed Multi-Agent Architecture
for Integrated Retail Operations**

## Citation

If you use this software in research, please refer to the
citation metadata provided in [CITATION.cff](CITATION.cff).

## Licence

This software is distributed under the MIT License.

See [LICENSE](LICENSE) for details.

## Author

Peter Olujimi