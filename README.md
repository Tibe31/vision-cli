# Vision CLI — Computer Vision Platform (monorepo)

**Vision CLI** is a modular Computer Vision platform built for
**reproducibility**, **scalability**, and **ease of use**. It covers the full
ML lifecycle — classification, object detection, segmentation, and anomaly
detection — with a single Windows entry point that manages environments,
resolves paths, and orchestrates training, testing, and export.

This repository is a **monorepo** that unifies what used to live in two separate
GitHub projects (`logos-engine` and `arche-data`). Code and data have different
lifecycles, so they remain cleanly separated into two top-level directories —
but now in **one place**, with one clone and one history.

```
vision-cli/
├── engine/          ← the ML platform (code, scripts, per-task environments)
│   ├── scripts/         orchestration + task pipelines (classification, …)
│   ├── envs/            per-task Conda environment files
│   ├── tests/
│   ├── pyproject.toml
│   └── README.md        ← deep engine documentation
├── data/            ← datasets, artifacts, and config templates (DVC-versioned)
│   ├── .dvc/            DVC configuration (local remote: ./dvc_storage)
│   ├── templates/       config.yaml / ml_pipeline.yaml templates
│   └── data/            per-commessa datasets (tracked by DVC, not git)
├── vision.bat       ← single entry point (delegates to engine launcher)
└── README.md        ← you are here
```

## Why one repo with two directories?

| Concern | How the monorepo handles it |
|---|---|
| **Discoverability** | One repo, one README, one clone — the engine/data relationship is obvious. |
| **Different lifecycles** | Engine code is versioned by git; large datasets are versioned by **DVC** inside `data/`. Git history stays small. |
| **Path coupling** | `engine/scripts/config_paths.py` resolves the data root as the sibling `../data` directory. In this layout `engine/` and `data/` are siblings under `vision-cli/`, so resolution works with **zero configuration**. |
| **Override** | Set `VISION_DATA_ROOT` (env var or `engine/.env`) to point the engine at a different data location when needed. |

## Quickstart

```bash
# 1 — Clone once (everything is here)
git clone https://github.com/Tibe31/vision-cli.git
cd vision-cli

# 2 — Create the per-task Conda environments (see engine/README.md for the list)
conda env create -f engine/envs/classification.yml
conda env create -f engine/envs/segmentation.yml
conda env create -f engine/envs/anomaly_detection.yml
conda env create -f engine/envs/object_detection.yml
# … plus dvc, tests, labelimg, mask_painter, openvino_env, openvino_quant, preprocessing

# 3 — Launch the platform
vision.bat
```

For the full task matrix, configuration format, and development workflow, see
**[engine/README.md](engine/README.md)**.

## Data versioning (DVC)

Datasets live under `data/data/<commessa>/…` and are tracked with
[DVC](https://dvc.org/). The git repository stores only the small `.dvc`
pointer files; the actual image blobs live in the DVC remote
(`data/dvc_storage/` by default). Use the **Salva Modifiche Dati (DVC)** menu
entry in `vision.bat` (or `engine/scripts/dvc_manager.py`) to version dataset
changes.
