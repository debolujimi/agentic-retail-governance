# Experimental Evaluation of a Governed Multi-Agent Architecture for Integrated Retail Operations

[![Python Tests](https://github.com/debolujimi/agentic-retail-governance/actions/workflows/tests.yml/badge.svg)](https://github.com/debolujimi/agentic-retail-governance/actions/workflows/tests.yml)

This repository contains the implementation and experimental evaluation of a governed multi-agent architecture for integrated retail operations.

The system implements five specialised operational agents:

1. Demand Sensing Agent
2. Inventory Management Agent
3. Procurement Agent
4. Pricing Agent
5. Customer Engagement Agent

The agents are orchestrated through a stateful LangGraph workflow, with cross-cutting mechanisms for governance, human approval, decision tracing, and failure recovery.

## Research Objective

The project investigates how a governed multi-agent architecture can support interconnected retail decision-making and how its architectural components behave under controlled operational and failure conditions.

The experimental evaluation includes:

- forecasting model comparison;
- architectural ablation;
- stochastic robustness testing;
- five-agent scenario evaluation;
- matched five-agent architecture comparison; and
- multi-agent versus single-agent topology evaluation.

## Key Experimental Results

The full five-agent architecture achieved a mean capability conformance of **97.15%** across 6,000 matched environments per configuration.

Removing specialised agents reduced mean capability conformance to:

- **69.56%** without the Pricing Agent;
- **73.00%** without the Customer Engagement Agent;
- **49.14%** for the three-agent core; and
- **49.14%** for the single-agent baseline.

A separate topology experiment showed that multi-agent decomposition reduced recomputation following downstream failures:

| Failure stage | Three-agent MAS | Single agent |
|---|---:|---:|
| No failure | 3 | 3 |
| Demand | 4 | 4 |
| Inventory | 4 | 5 |
| Procurement | 4 | 6 |

## Validation

The current validated repository baseline passes:

```text
593 tests
```

The complete test suite is also executed automatically through GitHub Actions using Python 3.11 on Ubuntu.

## Installation

Clone the repository:

```bash
git clone https://github.com/debolujimi/agentic-retail-governance.git
cd agentic-retail-governance
```

Create a Python 3.11 virtual environment.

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

Install the project dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For exact environment replication, see `requirements-lock.txt`.

## Running the Tests

From the repository root:

```bash
python -m pytest -q
```

## Reproducing the Experiments

Detailed instructions for reproducing the experimental evaluation, regenerating the controlled dataset, running the experimental workflows, and reproducing the publication tables and figures are provided in:

**[REPRODUCIBILITY.md](REPRODUCIBILITY.md)**

Dataset provenance and the distinction between the external M5/Kaggle data layer and the controlled experimental dataset are documented in:

**[DATA.md](DATA.md)**

## Repository Structure

```text
agentic-retail/
├── .github/workflows/        # Continuous integration
├── experiments/
│   ├── data/                 # Controlled experimental dataset
│   ├── reports/              # Publication table and figure generation
│   ├── results/              # Experimental and publication outputs
│   ├── runners/              # Experimental runners
│   ├── simulation/           # Experimental simulation components
│   └── statistics/           # Statistical analysis
├── src/                      # Core architecture and data components
├── tests/                    # Automated test suite
├── CITATION.cff              # Citation metadata
├── DATA.md                   # Dataset provenance and documentation
├── LICENSE                   # MIT License
├── README.md                 # Repository overview
├── REPRODUCIBILITY.md        # Reproduction instructions
├── requirements.txt          # Core dependencies
└── requirements-lock.txt     # Complete dependency snapshot
```

## Research Scope

The repository provides technical and operational evaluation of the architecture under controlled experimental conditions.

Contextual evaluation with South African SMME retailers, including usability, trust, task--technology fit, and owner-manager interaction, is reserved for subsequent research.

## Associated Manuscript

**Experimental Evaluation of a Governed Multi-Agent Architecture for Integrated Retail Operations**

## Citation

If you use this repository in research, please use the citation metadata provided in [`CITATION.cff`](CITATION.cff).

Final publication metadata and DOI information can be added when the associated manuscript is published.

## Licence

This project is distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

## Author

**Peter Olujimi**