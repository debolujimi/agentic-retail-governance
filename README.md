# Experimental Evaluation of a Governed Multi-Agent Architecture for Integrated Retail Operations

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
- matched five-agent architecture comparison;
- multi-agent versus single-agent topology evaluation.

## Key Experimental Results

The full five-agent architecture achieved a mean capability conformance of **97.15%** across 6,000 matched environments per configuration.

Removing specialised agents reduced mean capability conformance to:

- **69.56%** without the Pricing Agent;
- **73.00%** without the Customer Engagement Agent;
- **49.14%** for the three-agent core;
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

## Research Scope

The repository provides technical and operational evaluation of the architecture under controlled experimental conditions.

Contextual evaluation with South African SMME retailers, including usability, trust, task--technology fit, and owner-manager interaction, is reserved for subsequent research.

## Associated Manuscript

**Experimental Evaluation of a Governed Multi-Agent Architecture for Integrated Retail Operations**

## Author

Peter Olujimi