# Vision CLI — Engine

[![CI](https://github.com/Tibe31/vision-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/Tibe31/vision-cli/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Proprietary](https://img.shields.io/badge/license-proprietary-lightgrey.svg)]()
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

The **Vision CLI engine** is a modular ML platform for Computer Vision built for **reproducibility**, **scalability**, and **ease of use**. It cleanly separates engine code from project data and provides a single entry-point (`vision.bat`) that manages Conda environments, resolves paths, and orchestrates the full ML lifecycle.

---

## Architecture

```mermaid
flowchart TD
    subgraph engine ["engine/ (this monorepo)"]
        direction TB
        BAT["vision.bat\nEntry point"] --> SEL["model_selector.py\nInteractive model picker"]
        SEL --> CFG["config_paths.py\nCentral path registry"]
        CFG --> TRAIN["Task train scripts\nanomaly / classification\nsegmentation / object_detection"]
        CFG --> TEST["Task test scripts"]
        CFG --> DVC["dvc_manager.py\nDVC + Git workflow"]
    end

    subgraph data ["data/ (this monorepo)"]
        direction TB
        DATA["data/\n<commessa>/<model>/dataset"]
        ART["artifacts/\n<commessa>/<model>/models\n                   /onnx_models"]
        TMPL["templates/\nml_pipeline.yaml\nconfig.yaml"]
    end

    TRAIN -->|reads config| DATA
    TRAIN -->|writes checkpoints| ART
    DVC   -->|versions| DATA
    SEL   -->|reads| TMPL
```

### Key Architecture Decisions

| Decision | Rationale |
|---|---|
| **Monorepo, two directories** (`engine/` + `data/`) | Code and data share one repo for discoverability, but stay in separate top-level directories with distinct lifecycles: git versions the engine, DVC versions the datasets in `data/`. |
| **`config_paths.py` as single source of truth** | All filesystem paths are resolved once at import time. BAT scripts fetch paths via `python config_paths.py <key>`, eliminating hardcoded strings. |
| **Per-task Conda environments** | TensorFlow (classification), PyTorch Lightning (segmentation/anomaly), and YOLOv5 (object detection) have incompatible dependency trees. Isolation prevents conflicts. |
| **`ml_pipeline.yaml` + `config.yaml`** | Two-layer config: project-level registry (`ml_pipeline.yaml`) + model-level hyperparameters (`config.yaml`). The split keeps high-level orchestration separate from low-level tuning. |

---

## Supported Tasks

| Task | Framework | Export |
|---|---|---|
| **Image Classification** | TensorFlow / Keras (MobileNet) | ONNX via tf2onnx |
| **Object Detection** | YOLOv5 (PyTorch) | ONNX / OpenVINO |
| **Semantic Segmentation** | PyTorch Lightning + SMP (U-Net / FPN) | ONNX |
| **Anomaly Detection** | Anomalib (PaDiM, STFPM, …) | ONNX |

---

## Quickstart

### Prerequisites

- [Anaconda](https://www.anaconda.com/) or Miniconda
- [Git](https://git-scm.com/)
- [DVC](https://dvc.org/) (installed into the `dvc` Conda env, see below)
- Windows 10/11 (BAT scripts require `cmd.exe`)

### 1 — Clone the monorepo

```bash
git clone https://github.com/Tibe31/vision-cli.git
# Layout:
#   vision-cli/engine/   ← this directory
#   vision-cli/data/     ← datasets, templates, DVC pointers
```

`engine/` and `data/` are siblings inside the repo, so the data root resolves
automatically — no configuration required. To point the engine at a different
data location, create a `.env` file in the engine root (copy the template):

```bash
cp .env.example .env
```

Then edit `.env`:

```dotenv
VISION_DATA_ROOT=C:/path/to/another/data
```

The data root is resolved in this order of precedence:

1. `VISION_DATA_ROOT` system environment variable (highest priority)
2. `.env` file in the engine root
3. Sibling `../data` directory (default — the monorepo's `data/`)

### 2 — Create the task environments

Each Computer Vision task has its own Conda environment defined in `envs/`:

```bat
conda env create -f envs/classification.yml
conda env create -f envs/anomaly_detection.yml
conda env create -f envs/segmentation.yml
conda env create -f envs/object_detection.yml
conda env create -f envs/dvc.yml
```

### 3 — Run the test suite

```bat
conda activate tests
conda env create -f envs/tests.yml   # first time only
scripts\bat\run_pytest.bat
```

### 4 — Launch the platform

```bat
scripts\bat\vision.bat
```

---

## Repository Layout

```
engine/
├── .github/workflows/ci.yml       # GitHub Actions CI
├── envs/                           # Per-task Conda environment files
├── scripts/
│   ├── config_paths.py             # ← Central path registry (single source of truth)
│   ├── model_selector.py           # Interactive YAML model picker (stdout: SET commands)
│   ├── dvc_manager.py              # Interactive DVC + Git save workflow
│   ├── create_project.py           # Project scaffolding
│   ├── anomaly_detection/
│   │   ├── train.py
│   │   └── test.py
│   ├── classification/
│   │   ├── train.py
│   │   ├── test.py
│   │   └── model/image_classification_model.py
│   ├── segmentation/
│   │   ├── train.py
│   │   ├── test.py
│   │   └── src/                    # PyTorch Lightning modules
│   ├── object_detection/           # YOLOv5 wrappers
│   └── bat/                        # Windows batch entry points
├── tests/
│   ├── test_artifact_flow.py       # Integration tests (mock scripts)
│   ├── test_dvc_manager_unit.py    # Unit tests (no side effects)
│   └── mocks/
├── pyproject.toml                  # Project metadata, ruff + mypy config
└── README.md
```

---

## Configuration Files

### `data/data/<commessa>/ml_pipeline.yaml`

Project-level registry. Lists all models for a client project (*commessa*):

```yaml
project_name: 1230
models:
  - model: st1
    type: anomaly_detection
    env: anomaly_detection
  - model: st2
    type: classification
    env: classification
```

### `data/data/<commessa>/<model>/config.yaml`

Model-level hyperparameters. Consumed directly by the task training script:

```yaml
epochs: 50
batch_size: 16
lr: 0.001
model:
  input_shape: [224, 224, 3]
  num_classes: 2
  dropout: 0.3
  gaussian_noise: 0.1
augmentation:
  train:
    horizontal_flip: true
    rotation_range: 15
  val: {}
```

---

## Development

### Code style

The project uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting.
Run a full check with:

```bash
pip install ruff
ruff check scripts/ tests/
ruff format scripts/ tests/
```

Optional static typing via [Mypy](https://mypy.readthedocs.io/):

```bash
pip install mypy
mypy scripts/
```

### Pre-commit hooks (recommended)

```bash
pip install pre-commit
pre-commit install
```

See `.pre-commit-config.yaml` for the configured hooks.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on branching, commit
messages, and the pull-request workflow.

---

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for a version history.
