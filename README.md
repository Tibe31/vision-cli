# Vision CLI — a modular Computer Vision platform

[![CI](https://github.com/Tibe31/vision-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/Tibe31/vision-cli/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Managed with uv](https://img.shields.io/badge/managed%20with-uv-de5fe9.svg)](https://github.com/astral-sh/uv)

**One command line to run the full Computer Vision lifecycle** — create a project,
label, train, test, measure real metrics, and export for edge deployment —
across **classification, object detection, instance segmentation and anomaly
detection**, with **pluggable model backends** (Ultralytics YOLO, RF-DETR,
PyTorch/SMP, Anomalib) each running in its own isolated environment.

> Built as a real industrial-inspection platform, then hardened into a portfolio
> project: incremental, documented refactoring that removed **~44k lines of
> vendored dependencies** and replaced them with a clean, tested, pluggable
> architecture.

![Vision CLI — interactive menu](docs/Animation.gif)

![Vision CLI — image inference in the Streamlit UI](docs/UI_animation.gif)

<!-- A static still of the menu is in docs/cli_menu.png if you prefer it. -->


---

## Highlights

- 🧩 **Pluggable backends** — one declarative registry; adding a model family is one entry. Object detection ships **two** backends (Ultralytics YOLO *and* RF-DETR); instance segmentation ships **three** (YOLO-seg, RF-DETR-seg, PyTorch/SMP).
- 🔬 **Real metrics, not just training loss** — `evaluate` reports mAP50/mAP50-95 (detection), mask mAP / IoU / Dice (segmentation), accuracy / F1 / ROC-AUC (classification); it also runs **automatically after every training**.
- 🩺 **Dataset health checks** — `check-dataset` validates the data *before* you spend GPU time: label format, class ids in range, coordinates normalized, image/label (or image/mask) pairing, and — when Pillow is available — corrupt files, per task.
- 🧪 **Model selection built in** — `compare` trains several backends (YOLO vs RF-DETR, any version/size) on the *same* dataset and reports accuracy **vs** latency **vs** size with a plain-language trade-off verdict, so you pick the right model for *your* data — not a generic benchmark.
- 🔀 **Format bridging** — `convert-masks` turns a semantic-segmentation dataset (raster masks) into a ready-to-train instance-segmentation project (polygon labels + config) in **one command**, so the same annotated data feeds YOLO-seg / RF-DETR-seg and `compare`.
- 📦 **Edge-ready export** — ONNX → OpenVINO → **INT8 quantization** with *model-aware* calibration (the input normalization is picked per model family, a detail most "glue-code" pipelines get wrong).
- 🖼️ **Visual inference UI** — `ui` opens a local **Streamlit** app: upload an image and see the result rendered — bounding boxes, instance polygons, a semantic-mask overlay, the predicted class + probabilities, or the anomaly heat-map + score, depending on the task (plus the total prediction time for that image). It reuses each backend's exact postprocessing and the exported ONNX/OpenVINO by default. Covers **classification**, **object detection** (YOLO & RF-DETR), **segmentation** (semantic + instance) and **anomaly detection** — and a **demo mode** (`--demo`) to try a COCO-pretrained model with no project or training.
- 🔁 **Reproducible by construction** — every task runs in its own [uv](https://github.com/astral-sh/uv) environment with a committed lockfile; datasets are versioned with [DVC](https://dvc.org/). Clone → `uv sync` → identical environment, bit for bit.
- 🖱️ **Interactive *and* scriptable** — a guided menu for humans, plus fully non-interactive subcommands for CI/automation. The CI drives a real `check-dataset → train → evaluate → inference` cycle **for every one of the seven task types**, on synthetic projects built through the same scaffold a user gets.
- ⏱️ **One early-stopping knob** — `patience` behaves the same across every trainable task (native for YOLO, Lightning `EarlyStopping` for segmentation, `early_stopping_patience` for RF-DETR, a checkpoint-based counter for classification); omit it to train every epoch.
- 🎮 **Instant playground** — `demo` runs a COCO-pretrained detector/segmenter on any folder of images with **no project and no training**.
- ✅ **Tested & linted** — unit + integration + end-to-end tests, ruff-clean, GitHub Actions CI.

---

## What this project demonstrates

Beyond "it trains models", this repository is evidence of the engineering that
production Computer Vision actually requires:

| Challenge | How it is solved here |
|---|---|
| **Incompatible ML dependency trees** (Anomalib/Lightning 1.9 vs Ultralytics vs RF-DETR vs CUDA-12.8 torch) | One isolated **uv environment per task**, provisioned on demand; the orchestrator launches each task as a subprocess in the right env. |
| **Extensibility without rewrites** | A declarative **backend registry** — adding RF-DETR segmentation touched *zero* dispatch logic (Open/Closed in practice). |
| **Edge deployment** | Full **ONNX → OpenVINO → INT8** path, with calibration normalization chosen per model family (ImageNet vs `[0,1]`). |
| **Data & config discipline** | **DVC** for datasets, **pydantic** schema validation for every `config.yaml` (typos become explicit errors *before* a task launches). |
| **Modern GPU support** | Native **Blackwell (RTX 50xx / sm_120)** training via pinned CUDA-12.8 wheels on Windows. |
| **Sustainable evolution** | The git history is the story: **atomic, motivated commits** with counter-tests (e.g. RF-DETR: a 1-epoch checkpoint scores mAP 0.0, a 6-epoch retrain scores 1.0 — proving the metric pipeline actually discriminates). |

---

## Supported tasks

| Task | Backends | Export |
|---|---|---|
| **Image Classification** | PyTorch + torchvision (MobileNetV2) | ONNX / OpenVINO |
| **Object Detection** | Ultralytics YOLO (v5/v8/v9/v10/v11) **or** RF-DETR (Roboflow) | ONNX / OpenVINO |
| **Instance Segmentation** | Ultralytics YOLO-seg, RF-DETR-seg, or PyTorch/SMP (U-Net / FPN) | ONNX |
| **Anomaly Detection** | Anomalib (PaDiM, STFPM, …) | ONNX |

---

## Architecture

The engine (code) and the data (datasets/artifacts) live in one monorepo but in
two top-level directories with different lifecycles: **git** versions the engine,
**DVC** versions the datasets.

```mermaid
flowchart TD
    BAT["vision.bat / CLI<br/>menu + subcommands"] --> REG["backend registry<br/>(model_type → env + scripts)"]
    REG --> ENV["uv env resolver<br/>(one venv per task)"]
    ENV --> T1["classification"]
    ENV --> T2["object detection<br/>YOLO · RF-DETR"]
    ENV --> T3["segmentation<br/>SMP · YOLO-seg · RF-DETR-seg"]
    ENV --> T4["anomaly detection"]
    T1 & T2 & T3 & T4 --> ART["artifacts/<br/>checkpoints · ONNX · metrics.json"]
    REG --> EXP["export<br/>ONNX → OpenVINO → INT8"]
    DVC["DVC"] --> DATA["data/<br/>datasets (versioned)"]
```

The design decisions behind this structure — why one uv env per task, the
backend registry, model-aware INT8 calibration — are documented in
**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

Full engine documentation, config format and dev workflow:
**[engine/README.md](engine/README.md)**.

Working on this codebase (human or AI agent)? **[AGENTS.md](AGENTS.md)** is the
onboarding sheet: invariants, the verification recipe for each kind of change, the
traps that already cost debugging time, and an honest list of what is *not* covered.

---

## Quickstart

```bash
# 1 — Clone (engine + data are both here)
git clone https://github.com/Tibe31/vision-cli.git
cd vision-cli

# 2 — Install uv (https://docs.astral.sh/uv/). It manages Python + every dependency.
#     Environments are created on demand at first use; nothing touches system Python.

# 3 — Launch the platform (auto-syncs any missing environment)
vision.bat
```

### Interactive menu *or* scriptable commands

The same CLI serves both; the choice is implicit in how you invoke it.

```bat
REM Interactive: a guided menu, prompts for every choice
vision.bat

REM Non-interactive: subcommand = what to do, args = on what.
REM With <model> on the command line no prompt is shown — scriptable and CI-friendly.
vision.bat new   1230 st1 object_detection_rfdetr   REM scaffold an RF-DETR project
vision.bat train 1230 st1                           REM train (metrics run automatically at the end)
vision.bat test  1230 st1 --conf-thres 0.4          REM inference → annotated images + labels
vision.bat evaluate 1230 st1                         REM mAP / IoU / F1 on a labelled split
vision.bat check-dataset 1230 st1                    REM validate the dataset before training
vision.bat ui 1230 st1                               REM Streamlit GUI: upload an image, see the result (Ctrl+C to stop)
vision.bat ui --demo --backend yolo --variant yolo11n  REM GUI demo: a COCO-pretrained model, no project needed

REM Decide which model to use — train several on your data and compare them:
vision.bat compare 1230 st1 --backends yolov5n,yolov8n,yolo11n,rfdetr_nano

REM Reuse a semantic-segmentation dataset (raster masks) for instance segmentation:
REM one command scaffolds a ready-to-train project (images + polygon labels + config)...
vision.bat convert-masks 1722 st1-seg --to-project st1-iseg --type yolo_segmentation
REM ...then compare instance-seg backends on it:
vision.bat compare 1722 st1-iseg --backends yolo11n-seg,rfdetr_seg_nano

REM Try a COCO-pretrained model on any images — no project, no training:
vision.bat demo --task detection    --backend yolo   --variant yolo11n --images C:\photos
vision.bat demo --task segmentation --backend rfdetr --variant nano    --images C:\photos
```

### Compact RF-DETR ONNX for CPU

To export official pretrained detection weights, open `vision.bat`, choose
**6. Export Model to ONNX**. Choose **2. Pretrained Ultralytics YOLO model**
for detection or instance segmentation, or **3. Pretrained RF-DETR detection
model**. Enter the model variant, format and destination. Both backends download
their weights on first use and work without a project or training run.

FP16 converts the standard ONNX graph. INT8 requires calibration images.
Atto, Femto, and Pico also offer compact CPU export. The default destination is
`data/artifacts/pretrained/`.

To try an exported model on your own images, choose **11. Demo Pretrained
Model (COCO)**, then **2. Test an exported ONNX model** or **3. Test an exported
OpenVINO model**. Enter the `.onnx` or `.xml` file and image folder; the CLI
detects YOLO vs RF-DETR from the export metadata. Keep the OpenVINO `.xml`,
`.bin`, and `.json` files together; the JSON stores the backend and class names.
Standard RF-DETR ONNX uses CUDA when available and otherwise reports CPU fallback. To
refresh its runtime after updating the repository, run
`uv sync --locked --project engine/envs/object_detection_rfdetr`. Annotated
results and timings go under `data/artifacts/_demo/`. No project or
`test_folder/` is required.

For compact export from a trained run, set `model: rfdetr_atto`,
`rfdetr_femto`, or `rfdetr_pico` in an RF-DETR detection project. If the RF-DETR environment already exists, refresh it with
`uv sync --locked --project engine/envs/object_detection_rfdetr`. After training,
export the selected run and test it with ONNX Runtime.

```bat
vision.bat export-onnx 1230 st1 --run my_run --compact-cpu --size-limit-bytes 8000000
vision.bat test 1230 st1 --run my_run --onnx
```

The experimental export writes `onnx_models/<run>_rfdetr_cpu.onnx` for batch-1 CPU
inference without calibration. The byte limit is optional and should be chosen
for the model. `test --onnx` and the UI prefer the compact artifact when present.
RF-DETR Plus weights use Roboflow's Platform Model License.
The standard and compact exporters accept the official pretrained files
`rf-detr-atto.pth`, `rf-detr-femto.pth` and `rf-detr-pico.pth` under their
original names. For weights without architecture metadata, the exporter verifies
the file against the RF-DETR+ registry before loading the corresponding variant.

In a CPU smoke run with pretrained weights, Atto exported to 7.13 MB, Femto to
11.77 MB, and Pico to 13.10 MB. Choose the optional byte budget accordingly.

Every push to `develop` runs lint, pytest, and the Windows training and
inference smoke matrix. Pytest generates synthetic images to validate datasets
for every backend. The matrix also trains RF-DETR Atto, exports its compact CPU
ONNX under 8 MB, and runs inference with that file.
See the [engine test guide](engine/README.md#3--run-the-test-suite).

> Projects are addressed as `<project> <model>` (in the code, `commessa`/`modello`
> — the platform's industrial job-order origin). The interactive menu is in
> Italian; the subcommands are language-neutral.

---

## Results

`compare` is a **decision tool, not a fixed benchmark**: it trains each backend on
**your** labelled dataset (same seeded split, same epochs), then writes
`artifacts/<project>/<model>/compare/<comparison-id>/comparison.{md,json}` with the numbers that
actually drive the choice — accuracy, latency and size — plus a plain-language
verdict. The table is therefore produced *on your data*, in this shape:

| Backend      | mAP50 | mAP50-95 | ms/img | size (MB) |
|--------------|:-----:|:--------:|:------:|:---------:|
| yolo11n      |  …    |    …     |   …    |    …      |
| rfdetr_nano  |  …    |    …     |   …    |    …      |

```bash
vision.bat compare <project> <model> --backends yolo11n,rfdetr_nano --epochs 50
```

> Off-the-shelf COCO scores are published by the model authors; `compare` instead
> answers the question that matters for a real project — *which backend is best on
> **my** data?* — so the numbers are yours to generate, not a generic leaderboard.

---

## Locate project results

Run `vision.bat info <project> <model>` or choose **Project Info** (17) to see the
resolved dataset, configuration, artifacts, and checkpoints.

Each new comparison writes its report under
`artifacts/<project>/<model>/compare/<comparison-id>/`. Each backend gets a
directory under `runs/<run-id>/` in the same model's artifacts, with its effective
configuration, checkpoint, exports, and metrics. Use the run
ID from `info` with `test`, `evaluate`, `export-onnx`, or `ui`.
Each `train` invocation creates a distinct `runs/<run-id>/` directory and saves
the effective training configuration there as `config.yaml`. Each
`test` of that run writes predictions and `timings.json` in
`inference/<test-id>/`. Within the run, classification, semantic segmentation,
anomaly detection and RF-DETR save their checkpoints directly in `models/`.
Ultralytics YOLO saves detection and instance segmentation weights in
`models/weights/`. See the [checkpoint filenames by task](engine/README.md#training-checkpoints).

Dataset images live in the project dataset. For automatic splits, each run saves
its file list in `split.json`. Backends build their input folders in the system
temporary directory and release them when the command finishes.
Inference writes predictions, timing reports and task-specific visualizations
under artifacts. Classification records per-image scores in `predictions.json`.

### ONNX precision and inference timing

```bat
vision.bat export-onnx <project> <model> --run <run-id> --precision fp16
vision.bat export-onnx <project> <model> --run <run-id> --precision int8 --calibration-images C:\photos\calibration
vision.bat test <project> <model> --run <run-id> --onnx-precision int8 --images C:\photos\test
```

FP16 and INT8 are written next to the standard ONNX. INT8 uses static QDQ
quantization and calibrates on the run's validation split by default. Use
`--calibration-images` to supply a representative image folder. For dynamic
spatial inputs or custom preprocessing, `--calibration-npz` accepts a NumPy
archive with an `images` array (or the ONNX input name) of already preprocessed
inputs. Calibration images need no labels, but should resemble the images used
at inference. RF-DETR INT8 export compares detections with the FP32 model on
calibration samples and refuses to save an INT8 graph when detections collapse.
INT8 does not guarantee faster inference, especially on CUDA; measure it on the
target device and use FP16 when it is faster or more accurate. The compact
RF-DETR CPU export uses its own recipe and remains available through
`--compact-cpu`. RF-DETR instance segmentation uses its
checkpoint to return masks.

### OpenVINO export

Choose **7. Export Model to OpenVINO** to export a trained project run, a
pretrained Ultralytics YOLO model, or a pretrained RF-DETR detection model.
The menu offers FP32, FP16 (default), and INT8. It creates a standard ONNX
model first if the chosen run has none, then converts it to an OpenVINO IR
(`.xml` and `.bin`). Trained-run exports stay under that run's
`openvino_models/<model>/` directory; pretrained exports default to
`data/artifacts/pretrained/openvino_models/`. INT8 also requires a folder of
representative calibration images; no labels are needed.

```bat
vision.bat export-openvino 1230 st1 --run my_run --precision fp16
vision.bat export-openvino 1230 st1 --run my_run --precision int8 --calibration-images C:\photos\calibration
```

RF-DETR instance segmentation exports remain detection-only in ONNX and IR;
use the checkpoint for masks. Measure INT8 accuracy and latency on the target
device before choosing it over FP16.

### Read the timing report

Run **Test** (menu item 4), or use the CLI with a run ID from **Project Info**
(menu item 17).

```bat
vision.bat test <project> <model> --run <run-id> --images C:\photos\test
```

All seven task types print three averages in milliseconds per image:
**preprocessing** prepares the model input, **inference** runs the model, and
**postprocessing** decodes outputs into scores, boxes or masks. The report
lives at `runs/<run-id>/inference/<test-id>/timings.json` inside the model's
artifacts. It records the model file, engine, device, number of measured images
and model load time when available.

The first forward pass is saved as warm-up and excluded from all three means.
For batch inference, the entire first batch is warm-up. A single-pass test
shows `n/a` in the terminal and `null` in the JSON. Output file writes are
excluded from the stage timings.

The pretrained RF-DETR demo excludes its first successful prediction from the
displayed average as well. With only one image, it reports `n/a`.

In **4. Test**, choose `auto`, `cpu`, or `cuda` for classification, YOLO,
RF-DETR, and semantic segmentation. `vision.bat test <project> <model>
--device cpu|cuda|auto` provides the same choice in scripts. Anomaly detection
is CPU only. An explicit CUDA request fails if the selected runtime has no GPU
provider; `auto` selects an available device. In **11. Demo Pretrained Model**,
the same device choice is available for YOLO and RF-DETR.

Input size can be overridden with `--input-size HEIGHT WIDTH` for YOLO and
semantic segmentation **checkpoints**. The menu offers this only for those
checkpoints. YOLO otherwise uses the project's `imgsz` (or Ultralytics'
default); semantic segmentation uses `model.input_size` from `config.yaml`.
RF-DETR and classification use their trained architecture's input resolution.
ONNX and OpenVINO models use the shape embedded at export, so resize them by
exporting a new model with the desired input shape. The pretrained YOLO demo
also accepts `--input-size HEIGHT WIDTH`.

`compare` shows the three stages side by side for each backend. The Streamlit
UI shows the total prediction time of the uploaded image, which can include
warm-up. Use `test` for the stage breakdown and steady-state averages.


## Data versioning (DVC)

New data roots place projects under `data/datasets/<project>/`. Existing roots
with registered projects under `data/data/` can still use that layout. Datasets
are tracked with
[DVC](https://dvc.org/): git stores only the small `.dvc` pointer files, while
the image blobs live in the DVC remote (`data/dvc_storage/` by default). Use the
**Salva Modifiche Dati (DVC)** menu entry (or `engine/scripts/dvc_manager.py`)
to version dataset changes.

---

## Requirements

- **Windows 10/11** — the launcher is a `.bat` shell and the GPU builds are
  pinned for native Windows CUDA. *(Linux/macOS support is on the roadmap.)*
- **[uv](https://docs.astral.sh/uv/)** — manages every Python version and
  dependency; nothing is installed into the system Python.
- An **NVIDIA GPU** is recommended for training (CUDA-12.8 wheels are pinned);
  everything also runs on CPU.

---

## Roadmap

- [x] Multi-backend `compare` command (train several backends on one dataset → side-by-side metrics/speed/size)
- [ ] Linux/macOS support
- [x] Visual inference UI (Streamlit `ui` — classification, detection, segmentation & anomaly)
- [ ] Anomaly detection on GPU (Anomalib Engine-API upgrade)

---

## License

Released under the [MIT License](LICENSE).
