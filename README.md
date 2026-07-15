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
│   ├── envs/            per-task uv environments (one project each)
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

## Requirements

- **Windows 10/11** — the platform currently targets Windows (the launcher is a
  `.bat` shell, uv environments resolve `Scripts/python.exe`, and the GPU
  builds are pinned for native Windows CUDA). Linux/macOS support is on the
  roadmap.
- **[uv](https://docs.astral.sh/uv/)** — manages every Python version and
  dependency tree; nothing is installed into the system Python.
- An NVIDIA GPU is recommended for training (CUDA 12.8 wheels are pinned for
  the training tasks); everything also runs on CPU.

## Quickstart

```bash
# 1 — Clone once (everything is here)
git clone https://github.com/Tibe31/vision-cli.git
cd vision-cli

# 2 — Install uv (https://docs.astral.sh/uv/) — it manages Python + deps.
#     Environments are created on demand the first time you launch a task,
#     but you can pre-provision any of them with `uv sync`:
uv sync --project engine/envs/classification
uv sync --project engine/envs/segmentation
uv sync --project engine/envs/anomaly_detection
uv sync --project engine/envs/object_detection
# … plus tests, labelimg, mask_painter, openvino_env, openvino_quant,
#     preprocessing — and the orchestration env: engine/

# 3 — Launch the platform (auto-syncs any missing environment via uv)
vision.bat
```

## Interactive menu or scriptable commands

Both modes ship with the same CLI — the choice is implicit in how you invoke it:

```bat
REM Interactive: guided menu, prompts for every choice
vision.bat

REM Non-interactive: subcommand = what to do, arguments = on what.
REM With <modello> on the command line no prompt is ever shown
REM (missing flags fall back to defaults) — scriptable and CI-friendly.
vision.bat train 1230 st1
vision.bat test  1230 st1 --conf-thres 0.4
vision.bat test  1230 st1 --mode onnx --model-path path\to\model.onnx
vision.bat evaluate 1230 st1
vision.bat export-dataset 1230 st1
vision.bat demo --task detection --backend yolo --variant yolo11n --images C:\photos
vision.bat demo --task segmentation --backend rfdetr --variant nano --images C:\photos
```

`demo` runs a COCO-pretrained model on any folder of images with **no project
or training** — choose the task (object **detection** or instance
**segmentation**) and the backend (Ultralytics YOLO or RF-DETR); the weights
are auto-downloaded and the annotated images (boxes or masks) carry real COCO
class names. A quick way to see detection/segmentation working in seconds.

`evaluate` measures a trained model on a labelled split with real metrics —
mAP50/mAP50-95 for detection (official Ultralytics val / supervision mAP for
RF-DETR), IoU/Dice for segmentation, accuracy/F1/ROC-AUC for classification —
printed and saved to `artifacts/<commessa>/<modello>/metrics/metrics.json`.
It also **runs automatically after every successful training** (skip with
`--no-evaluate`), so each run ends with its metrics report.

The CI runs a weekly end-to-end smoke this way: it scaffolds a synthetic
project and drives a real train → ONNX export → inference cycle through the
CLI with no human at the keyboard.

For the full task matrix, configuration format, and development workflow, see
**[engine/README.md](engine/README.md)**.

## Data versioning (DVC)

Datasets live under `data/data/<commessa>/…` and are tracked with
[DVC](https://dvc.org/). The git repository stores only the small `.dvc`
pointer files; the actual image blobs live in the DVC remote
(`data/dvc_storage/` by default). Use the **Salva Modifiche Dati (DVC)** menu
entry in `vision.bat` (or `engine/scripts/dvc_manager.py`) to version dataset
changes.

## License

Released under the [MIT License](LICENSE).
