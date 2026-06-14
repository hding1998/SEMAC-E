# SEMAC-E

Source code for **SEMAC-E: Dynamic Trust Weighting and Adaptive Cascade Routing for Resource-Constrained Heterogeneous Multi-Agent Edge Intelligence**.

This repository contains the algorithmic implementation and data-processing utilities used in the paper. It includes:

- `src/semac/` — Core SEMAC-E modules:
  - `stn.py` — Dynamic Trust Network (D-STN v4)
  - `ccr.py` — Adaptive Confidence-Calibrated Cascade Router (A-CCR)
  - `agent.py` — Agent and Expert Persona Assignment (EPA)
  - `cer.py` — Early-Confidence Exit Regularization (ECER)
- `src/data/` — Dataset converters and loader for public benchmarks
- `src/models/` — Local LLM client (Ollama) and cloud API client interfaces
- `src/evaluation/` — Evaluation metrics
- `src/baselines/` — Implementations of baseline methods used for comparison
- `config.py` — Example configuration for models, datasets, and CCR tiers
- `requirements.txt` — Python dependencies

## Datasets

All experiments use publicly available datasets. Please refer to the paper's *Data Availability Statement* for dataset sources and download instructions.

## Quick Start

```bash
pip install -r requirements.txt
# Configure your local model endpoints and API keys in config.py
```

## Note

This repository is limited to algorithmic and data-processing code. It does not contain manuscript materials, submission documents, or raw experimental records.
