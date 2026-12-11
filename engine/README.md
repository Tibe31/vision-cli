# Vision CLI — Engine

[![CI](https://github.com/Tibe31/vision-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/Tibe31/vision-cli/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](../LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

The **Vision CLI engine** is a modular ML platform for Computer Vision built for **reproducibility**, **scalability**, and **ease of use**. It cleanly separates engine code from project data and provides a single entry-point (`vision.bat`, a thin shell over the Python CLI `scripts/cli.py`) that manages per-task uv environments, resolves paths, and orchestrates the full ML lifecycle.

---

## Architecture

```mermaid
flowchart TD
    subgraph engine ["engine/ (this monorepo)"]
        direction TB
        BAT["vision.bat\nthin shell"] --> CLI["cli.py\nPython launcher + menu"]
        CLI --> SEL["model_selector.py\nInteractive model picker"]
        CLI --> ENV["cli_utils.py\nuv env resolution\n+ task launching"]
        SEL --> CFG["config_paths.py\nCentral path registry"]
        ENV --> CFG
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
| **`config_paths.py` as single source of truth** | All filesystem paths are resolved once at import time. The Python CLI imports it directly (and the path keys remain CLI-queryable via `python config_paths.py <key>`), eliminating hardcoded strings. |
| **Per-task uv environments** | TensorFlow (classification), PyTorch Lightning (segmentation/anomaly), and Ultralytics YOLO (object detection) have incompatible dependency trees and Python versions. Each task is a separate uv project under `envs/<task>/` with its own lockfile and `.venv`. |
| **`ml_pipeline.yaml` + `config.yaml`** | Two-layer config: project-level registry (`ml_pipeline.yaml`) + model-level hyperparameters (`config.yaml`). The split keeps high-level orchestration separate from low-level tuning. |

---

## Supported Tasks

| Task | Framework | Export |
|---|---|---|
| **Image Classification** | PyTorch + torchvision (MobileNetV2) | ONNX (native torch) |
| **Object Detection** | Ultralytics YOLO (v5/v8/v11/…) or RF-DETR (Roboflow) | ONNX / OpenVINO |
| **Instance Segmentation** | Ultralytics YOLO-seg or RF-DETR-seg (`RFDETRSeg*`) | ONNX |
| **Semantic Segmentation** | PyTorch Lightning + SMP (U-Net / FPN) | ONNX |
| **Anomaly Detection** | Anomalib (PaDiM, STFPM, …) | ONNX |

---

## Quickstart

### Prerequisites

- [uv](https://docs.astral.sh/uv/) — manages Python interpreters, virtual
  environments, and dependencies (replaces Conda + pip)
- [Git](https://git-scm.com/)
- Windows 10/11 (BAT scripts require `cmd.exe`)

> DVC is provided by the orchestration environment (`engine/`), so no separate
> install is needed.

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

### 2 — Provision the task environments

Each Computer Vision task is its own **uv project** under `envs/<task>/`
(separate Python version + dependency tree). The launcher provisions them on
demand, or you can do it up front:

```bat
uv sync --project envs/classification
uv sync --project envs/anomaly_detection
uv sync --project envs/segmentation
uv sync --project envs/object_detection
uv sync --locked --project envs/object_detection_rfdetr
uv sync --project .            REM orchestration env (path resolving, DVC)
```

### 3 — Run the test suite

```bat
scripts\bat\run_pytest.bat
```

`run_pytest.bat` syncs the `envs/tests` environment on first use and runs
pytest from it — no manual activation needed.

The sole GitHub Actions trigger is a push to `develop`. Each push runs Ruff,
pytest and the Windows training and inference matrix. Pytest exercises dataset
validation through the CLI on generated images for all seven task types. The
matrix includes an additional RF-DETR Atto run that exports compact CPU ONNX
under 8 MB and uses it for inference. Each matrix job uses a temporary
`VISION_DATA_ROOT` with a copy of the templates and checks for a non-empty
checkpoint and inference image.
See the [CI workflow](../.github/workflows/ci.yml).

### 4 — Launch the platform

```bat
scripts\bat\vision.bat
```

---

## Repository Layout

```
engine/
├── .github/workflows/ci.yml       # GitHub Actions CI
├── envs/                           # Per-task uv environments (one project each)
├── scripts/
│   ├── cli.py                      # ← Python launcher + interactive menu (entry point)
│   ├── cli_utils.py                # uv env resolution + task launching
│   ├── config_paths.py            # Central path registry (single source of truth)
│   ├── model_selector.py          # Interactive YAML model picker (choose_model())
│   ├── dvc_manager.py             # Interactive DVC + Git save workflow
│   ├── create_project.py          # Project scaffolding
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
│   ├── object_detection/           # Ultralytics YOLO wrappers (train.py / test.py)
│   └── bat/                        # vision.bat (thin shell) + _resolve_py / run_pytest
├── tests/
│   ├── test_artifact_flow.py       # Integration tests (mock scripts)
│   ├── test_dvc_manager_unit.py    # Unit tests (no side effects)
│   └── mocks/
├── pyproject.toml                  # Project metadata, ruff + mypy config
└── README.md
```

---

## Configuration Files

### `data/datasets/<commessa>/ml_pipeline.yaml`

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

### `data/datasets/<commessa>/<model>/config.yaml`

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

## Runs and inference reports

Training writes a configuration snapshot, checkpoints, exports and evaluation
metrics under `artifacts/<project>/<model>/runs/<run-id>/`. For automatic splits,
`split.json` records dataset-relative paths and split membership. Keep the source
files at those paths for later evaluation and INT8 calibration. Backend input
folders and RF-DETR COCO annotations with linked source images use temporary
storage for the command lifetime. No dataset images or links are retained in
artifacts. Place custom inference inputs in the project's `test_folder/` or
pass `--images`. Evaluation, export calibration, and inference rebuild temporary
input folders from the saved manifest. Keep dataset files at their recorded paths.
Older runs can read their original split paths.

### Training checkpoints

Paths below are relative to `data/artifacts/<project>/<model>/runs/<run-id>/`.
Open the run's `config.yaml` for the effective training settings. Use
`vision.bat info <project> <model>` to find the checkpoint, including in older
runs that repeat the run ID under `models/`.

| Task type | Checkpoint within the run |
|---|---|
| `classification` | `models/<model_name>.pt` |
| `object_detection` (YOLO) | `models/weights/best.pt` |
| `yolo_segmentation` | `models/weights/best.pt` |
| `object_detection_rfdetr` | `models/checkpoint_best_total.pth` |
| `rfdetr_segmentation` | `models/checkpoint_best_total.pth` |
| `segmentation` (semantic) | `models/best_model.ckpt` with the supplied template. Set `output.checkpoint_name` to customize the filename. |
| `anomaly_detection` | `models/model.ckpt` with the default PaDiM configuration |

### Inference reports

Each test of an isolated run writes a fresh `inference/<test-id>/timings.json`.
This applies to classification, YOLO and RF-DETR detection, YOLO and RF-DETR
instance segmentation, semantic segmentation, and anomaly detection.

| Field | Meaning |
|---|---|
| `model`, `engine`, `device` | Model file and runtime used for this test |
| `load_ms` | Model or session initialization time, when available |
| `warmup` | Image count and stage durations for the first forward pass |
| `measured_images` | Number of images after the warm-up pass |
| `mean_ms_per_image` | Mean preprocessing, inference and postprocessing times |

The first pass still produces predictions. Its timings appear only under
`warmup`. For batched backends, steady-state totals are divided by the number
of measured images. When that count is zero the averages are `null`.
`evaluate` adds per-stage averages to `metrics.json` for classification,
detection and segmentation when there are measured samples. Anomaly detection
reports stage timings through `test`.

See [ONNX precision and inference timing](../README.md#onnx-precision-and-inference-timing)
for the FP16 and calibration-based INT8 commands.

### Exporting pretrained RF-DETR

Choose **Export Model to ONNX** from the interactive menu. Pretrained Ultralytics
YOLO supports detection and instance segmentation. Enter a model name such as
`yolo11n`, `yolo11s`, `yolov8n`, or `yolov8s`. For segmentation, choose the
task and append `-seg` if it is absent. Pretrained RF-DETR export currently
supports detection variants. Both backends download weights on first use and
work without a project or training run. FP16 converts the standard ONNX graph.
INT8 requires calibration images. RF-DETR Atto, Femto, and Pico also support
compact CPU ONNX export. The default destination is
`data/artifacts/pretrained/<model>_<precision>.onnx`.

Menu **11. Demo Pretrained Model (COCO)** also includes **Test an exported ONNX
model**. Enter the ONNX file, an image folder, and whether it is an RF-DETR or
Ultralytics model. Annotated results, labels, and timings are saved under
`data/artifacts/_demo/`. This path needs no project configuration or training run.


## RF-DETR compact ONNX

RF-DETR detection supports the Plus variants `rfdetr_atto`, `rfdetr_femto`, and
`rfdetr_pico`. Its uv environment uses PyTorch 2.11 with CUDA 12.8. After training,
run the following from the repository root.

```bat
vision.bat export-onnx <project> <model> --run <run> --compact-cpu
vision.bat test <project> <model> --run <run> --onnx
```

Add `--size-limit-bytes 8000000` to enforce an exclusive 8 MB size budget on
the export. The compact ONNX targets ONNX Runtime on CPU, uses opset 23 and
batch 1, and is stored alongside the standard export. Keep the standard export
for OpenVINO conversion. The standard RF-DETR ONNX can use CUDA through the
RF-DETR environment's `onnxruntime-gpu`; the test command selects CUDA when the
CUDA execution provider is available. The compact export is experimental and
remains CPU-only. If the RF-DETR environment predates this runtime change, run
`uv sync --locked --project engine/envs/object_detection_rfdetr`.

## Development

### Code style

The project uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting.
The dev tooling (ruff, mypy, pre-commit) lives in the orchestration env's `dev`
dependency group:

```bash
uv sync --project . --group dev
uv run --project . ruff check scripts/ tests/
uv run --project . ruff format scripts/ tests/
```

Optional static typing via [Mypy](https://mypy.readthedocs.io/):

```bash
uv run --project . mypy scripts/
```

### Pre-commit hooks (recommended)

```bash
uv run --project . pre-commit install
```

See `.pre-commit-config.yaml` for the configured hooks.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on branching, commit
messages, and the pull-request workflow.

---

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for a version history.
