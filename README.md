# SatonaFM

SatonaFM is a Python recommendation-system library built around hybrid latent-factor models. It provides an estimator, sparse interaction-data utilities, ranking objectives, and evaluation helpers for learning user and item representations.

> This repository contains a substantial recommender-system codebase. Review its source history and licensing provenance before redistributing modified or bundled copies.

## Capabilities

- Feature-based user and item embeddings.
- Logistic, Bayesian Personalized Ranking (BPR), WARP, and WARP-kOS objectives.
- Adagrad and Adadelta learning schedules.
- Sparse interaction matrices and recommendation scoring.
- Evaluation and cross-validation utilities.
- Optional native acceleration, with an OpenMP build variant where supported.

## Repository layout

- `satonafm/`: estimator, data utilities, evaluation, and dataset loaders.
- `tests/`: API, data, evaluation, and model tests.
- `examples/`: notebooks and example datasets.
- `doc/`: Sphinx documentation sources.

## Installation

A C compiler is required to build the native extension. On Linux, install your distribution's build tools first. Then create an isolated environment and install the project:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The build configuration selects the non-OpenMP extension on Windows and macOS, and the OpenMP variant on supported other platforms. Native compiler availability and flags vary by operating system.

## Run tests

```bash
python -m pip install pytest flake8
python -m pytest
python -m flake8 satonafm tests
```

## Minimal example

The exact input shape and sparse-matrix requirements are documented in the estimator API and the examples:

```python
from satonafm import SatonaFM

model = SatonaFM(no_components=30, loss="warp", random_state=42)
# Fit the model with the user-item interaction matrix described in doc/quickstart.rst.
```

## Development notes

- Keep native extension changes covered by tests on supported platforms.
- Avoid machine-specific compiler flags in portable builds.
- Record compatibility changes and model behavior changes in the changelog.
- Do not commit downloaded datasets, generated build output, or private data.

## License and provenance

The packaging metadata currently declares MIT, but a root-level license file is not present in this repository snapshot. Confirm the applicable upstream license and preserve all required copyright notices before publishing a release.
