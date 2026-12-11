# Architecture & design decisions

This document records the *why* behind Vision CLI's structure — the non-obvious
engineering decisions, the constraints that forced them, and the trade-offs
taken. For the user-facing overview see the [root README](../README.md); for the
config format and dev workflow see [engine/README.md](../engine/README.md).

---

## Overview

Vision CLI is a Computer Vision platform (a monorepo of `engine/` code +
`data/` datasets) covering **classification, object detection, instance
segmentation and anomaly detection**. A single Python CLI orchestrates the full
lifecycle — scaffold a project, label, train, evaluate, compare backends, and
export for edge deployment.

It started life as an internal industrial-inspection tool in which **~44k of
~55k lines were two *vendored* (copy-pasted) libraries** inside
`engine/scripts/`: Anomalib (~26k lines, never modified) and YOLOv5 (~18k lines,
only ~5 files actually integrated). Orchestration lived in ~8 fragile `.bat`
files that exchanged data with Python through `set "…"` and temp files.

The refactor had three goals, each of which shaped the current architecture:

1. **De-vendoring** — delete the clones, consume the libraries as pinned uv
   dependencies.
2. **Version pluggability along two independent axes:**
   - *Model axis* — pick the model family/size per project (YOLO v5/v8/v11…,
     Anomalib model) at **runtime**, via a field in `config.yaml`.
   - *Package axis* — pin the library version per task at **build time**, in
     that task's uv environment.
3. **Maintainability** — replace the `.bat` orchestration with a single testable
   Python CLI.

---

## Repository layout: two lifecycles, one repo

- **Git** versions the engine, templates, environment locks and DVC pointers.
- **DVC** snapshots projects under `data/datasets/`. Dataset blobs live in the
  configured DVC remote (`data/dvc_storage/` by default).
- **Local artifacts** live under `data/artifacts/`, outside Git. New
  training jobs and comparisons keep their runs under `runs/<run-id>/` within the
  model's artifacts. Each run owns its configuration snapshot and its `models/`
  directory. Backends can keep their native checkpoint filenames because the
  run directory already isolates them. The run stores automatic split membership in
  `split.json`. Backends materialize split and COCO layouts with temporary links
  that are released after each command.
  See the [checkpoint layout by task](../engine/README.md#training-checkpoints).

YOLO (`dataset/{images,labels}`) is the **single source of truth** for
annotations; any COCO export is a derived deliverable, never a second master
copy.

---

## Core decision 1 — one uv environment per task

The tasks have **mutually incompatible dependency trees**: Anomalib pins
Lightning 1.9 / NumPy 1.26 / `setuptools<81`; Ultralytics and RF-DETR want
modern torch; the Blackwell GPU needs CUDA-12.8 wheels. No single virtualenv can
satisfy all of them.

So each task is its own [uv](https://github.com/astral-sh/uv) project under
`engine/envs/<task>/`, with an isolated `.venv` and a committed `uv.lock`.
Environments are **provisioned on demand** at first use (`uv sync`); nothing is
installed into the system Python. The orchestrator itself runs in the `engine`
env and launches each task as a **subprocess** using that task's interpreter.

`engine/envs/onnx_inspect` is a small support environment used to read ONNX model
metadata before the CLI chooses YOLO or RF-DETR. It keeps backend detection
independent of either ML stack and avoids loading a large task environment just
to inspect a model file.

Consequence worth knowing: because the CLI launches a task's interpreter
*directly* (rather than *activating* its venv), the venv's `Scripts`/`bin`
directory is not automatically on `PATH`. Tasks that shell out to a console
script bundled in their own venv (`dvc`, OpenVINO's converter, …) would not find
it. `cli_utils._task_env` fixes this centrally by prepending the interpreter's
directory to `PATH` for every task subprocess — the same result activation would
give.

### Pinning highlights (per task)

- **anomaly_detection** — `anomalib==0.7.0` (last version with the legacy
  `get_configurable_parameters`/`get_model`/`get_datamodule` API the wrappers
  use), `numpy==1.26.4` (imgaug uses `np.sctypes`, removed in NumPy 2),
  `setuptools<81` (Lightning 1.9 imports `pkg_resources`), plus `scikit-learn` +
  `requests` (imported upstream but not declared).
- **classification** — `torch==2.8.0` + `torchvision==0.23.0` from the **cu128**
  index (Blackwell), Python 3.11.
- **object_detection** — `ultralytics==8.3.166` + `onnx>=1.12,<1.18` (avoids
  Ultralytics' runtime AutoUpdate) + `onnxslim` + `onnxruntime`, on cu128 torch.
- **object_detection_rfdetr** — `rfdetr[train]` and
  `onnxruntime-gpu==1.26.0` on cu128 torch (rfdetr does not pin torch; ORT 1.26
  uses CUDA 12.8 and cuDNN 9, matching the cu128 stack).

All the GPU-capable envs use CUDA-12.8 wheels so training runs natively on a
**Blackwell (RTX 50xx / sm_120)** GPU on Windows — see the [GPU matrix](#gpu-support-matrix).

---

## Core decision 2 — declarative backend registry

`engine/scripts/backends.py` is a single declarative table mapping each
`model_type` to a frozen `Backend` record: which uv env it runs in, its
train/test/evaluate scripts, its config flag, whether it needs a test folder,
its input size, and its calibration normalization profile.

The CLI dispatches through this registry instead of a growing `if model_type ==
…` ladder. Adding a model family is **one entry**; for example, adding RF-DETR
instance segmentation touched *zero* dispatch logic (Open/Closed in practice).

Because the tasks run in different uv environments via subprocess, the registry
is **orchestration metadata**, not an in-process adapter — it tells the launcher
*how* to run a task, it does not import the task's code.

---

## Core decision 3 — Python CLI orchestration

`engine/scripts/cli.py` is the interactive menu **and** the non-interactive
subcommands (`new/train/test/evaluate/compare/export-onnx/export-openvino/…`).
`vision.bat` is a thin shell: `uv run --project engine python scripts/cli.py %*`.
Passing `<model>` on the command line suppresses every prompt, which makes the
same CLI fully scriptable for CI.

Two subtleties baked into the design:

- **`cli.py` uses `from __future__ import annotations`** — it must import under
  Python 3.9, where `str | None` is not valid at runtime.
- **`run_capture` captures only stdout.** The export scripts render their
  interactive selection menus on **stderr** and read the choice from stdin, so
  stderr must stay attached to the console; capturing it would leave the user
  staring at a blank prompt (a regression the BAT→Python port had to avoid).
- **Directory naming avoids shadowing.** `scripts/onnx_export/` and
  `scripts/openvino_export/` are named that way (not `onnx/`, `openvino/`)
  because `scripts/` is on `PYTHONPATH`; the bare names would shadow the real
  `openvino` package (`find_spec("openvino")` would resolve to the local folder).

---

## Task backends

### Classification — PyTorch / torchvision

Originally TensorFlow. TF 2.10 (the last version with native Windows GPU
support) targets CUDA 11.2 / Ampere and cannot use a Blackwell RTX 50xx GPU, so
it silently fell back to CPU. Ported to torch cu128 for native GPU. MobileNetV2
transfer learning; input in `[0,1]` (no ImageNet normalization). A checkpoint is
a single `.pt` dict (`state_dict`, `num_classes`, `input_shape`, `class_names`).
ONNX export is native `torch.onnx`, in-process — the old `tf2onnx` converter env
was removed. A binary model emits a single sigmoid logit, so the ONNX/OpenVINO
loaders treat `out_dim == 1` as `num_classes = 2`.

### Object detection — Ultralytics YOLO

The model is chosen in `config.yaml` via the `model:` field (`yolo11s`,
`yolov8s`, `yolov5su`, `yolo11s-seg`, …); versions are interchangeable without
touching code. The train/test wrappers are thin shells over the `YOLO` API.

Legacy YOLOv5 names (`yolov5n`) need a `.pt` suffix to trigger Ultralytics'
`yolov5n → yolov5nu` remap, so the trainer appends `.pt` to bare model names.
Auto-downloaded base weights are cached under a shared `data/pretrained/` dir
(via a `cache_cwd` context manager) rather than landing next to `vision.bat`.

`yolo_segmentation` is Ultralytics segmentation (polygon labels, `zero_one`
normalization) — deliberately **distinct** from the PyTorch/SMP `segmentation`
task (raster masks, ImageNet normalization).

### Object detection — RF-DETR (Roboflow)

A second, pluggable object-detection backend (a DETR-family transformer)
sitting next to Ultralytics. In the "New project" menu, after "Object
detection", the backend is chosen (`Ultralytics (YOLO)` / `RF-DETR`), producing
the `object_detection_rfdetr` model type with its own env.

- Labels stay in **YOLO** format. `yolo_coco.py` converts the (already
  auto-split) dataset into RF-DETR's COCO layout
  (`{train,valid,test}/_annotations.coco.json`) via `supervision`
  (`DetectionDataset.from_yolo → as_coco`) just before training. It writes the
  COCO annotation files and links the source images into each split. Variant is
  chosen in `config.yaml` (`model: rfdetr_nano|small|medium|large`);
  `num_classes` is inferred by RF-DETR from `len(categories)`.
- **Class mapping:** COCO `category_id = yolo_class + 1` (1-based); `predict`
  returns the original `category_id`, so `test.py` subtracts 1 to recover the
  YOLO class. Both `{0: dog}` and `[dog, cat]` name forms are accepted (labels
  always carry the integer id; names are display only).
- The wrappers force **UTF-8** on stdout/stderr — RF-DETR's Unicode metric
  tables crash on Windows' cp1252 codepage.

**RF-DETR ONNX/OpenVINO parity.** The exported ONNX runs `forward_export`
(padding mask = `None`) while the checkpoint runs `forward` (real masks); on
near-uniform inputs the top-k ordering diverges, but on real images the two
match to sub-pixel boxes and 3-decimal scores. The official
`rfdetr.models.postprocess.PostProcess(num_select=300)` maps the raw
`dets`/`labels` outputs to scores/labels/boxes for both the ONNX and OpenVINO
inference paths. RF-DETR **instance segmentation** ONNX/OpenVINO (mask outputs)
is intentionally not yet wired.

### Anomaly detection — Anomalib

Kept on the pinned Anomalib 0.7 legacy API; the train/test wrappers are
unchanged. This is the one task that runs on **CPU** (its torch is tied to
Anomalib 0.7 / Lightning 1.9; a GPU upgrade would require a newer Anomalib).

---

## Edge export & model-aware INT8 calibration

The export path is **ONNX → OpenVINO IR → INT8 quantization**.

- ONNX→IR conversion uses the OpenVINO **Python API**
  (`ov.convert_model` + `ov.save_model`, fp16-compressed) rather than the
  deprecated `mo` CLI — future-proof and independent of `PATH`.
- INT8 quantization uses **NNCF** via its Python API (no external CLI).

The key correctness detail is that **calibration preprocessing must match the
model's real input**. The normalization profile is a per-backend field
(`Backend.calib_normalization`), resolved from `ml_pipeline.yaml` and passed to
the quantizer:

- `zero_one` (`[0,1]`, no mean/std): classification, object_detection (YOLO),
  yolo_segmentation.
- `imagenet` (`[0,1]` + ImageNet mean/std): segmentation, object_detection_rfdetr.

Using ImageNet normalization unconditionally (as an earlier version did) is
correct for seg/RF-DETR but **wrong** for classification/YOLO, and quietly
degrades INT8 accuracy — the kind of detail most glue-code pipelines get wrong.

For YOLO specifically, OpenVINO IR must be wrapped in a `*_openvino_model/`
directory with a synthesized `metadata.yaml` (task, stride 32, batch 1, imgsz,
names) — the `YOLO` loader rejects a bare `.xml`.

---

## Metrics: real evaluation, not just training loss

`evaluate` produces genuine metrics on a labelled split (and runs automatically
after every successful training; `test` deliberately stays metric-free because
it runs on possibly-unlabelled folders):

- object detection / yolo_seg → official `YOLO.val` (mAP50 / mAP50-95 / P / R,
  plus mask metrics for `-seg`).
- RF-DETR → `supervision.MeanAveragePrecision` (GT from YOLO labels,
  predictions at ~0 threshold, COCO→YOLO id remap).
- segmentation → dataset IoU/Dice + per-image mean.
- classification → accuracy / P / R / F1 per class, confusion matrix, and
  (binary) AUC + optimal threshold.

The metric pipeline is validated by **counter-tests**: e.g. an RF-DETR 1-epoch
checkpoint scores mAP 0.0 and a 6-epoch retrain scores 1.0 on the same tiny set
— proof the pipeline actually discriminates rather than always reporting a
plausible number.

`compare` builds on `evaluate`: it trains several backends on the **same**
dataset (shared seeded auto-split, shared `--epochs`) and reports accuracy vs
latency vs size with a plain-language trade-off verdict. It is **sequential by
design** — one GPU, so parallel training would OOM and falsify the timing. The
effective config, split, checkpoint, exports, and metrics are stored per run.
Subprocesses receive the run directory through `VISION_RUN_DIR` and read the
original dataset through the normal data root. Each comparison writes a
separate report under `compare/<comparison-id>/`.

### Timing boundaries

`inference_timing.py` aggregates preprocessing, model execution and
postprocessing separately. YOLO reads the stage durations supplied by
Ultralytics. The other backends measure the boundaries around the model or
runtime call. Explicit PyTorch timers synchronize CUDA at those boundaries so
the measurement includes completion of asynchronous GPU work. Some backend
loaders include image decoding in preprocessing. Output file writes are kept
outside the stage totals.

The first prediction call is retained as warm-up and excluded from the
per-image means. A batched call excludes the whole first batch. Keep the
model format, device, input resolution and batch size consistent when
comparing measurements.


---

## Reproducibility & validation

- Every task pins its dependencies in a committed `uv.lock`; clone → `uv sync` →
  a bit-for-bit identical environment.
- Every `config.yaml` is validated against a **pydantic** schema
  (`config_schemas.py`, `extra="forbid"` with a "did you mean…" suggestion)
  *before* a task launches — typos become explicit errors instead of a crash
  deep inside training. Anomaly detection is excluded on purpose (its OmegaConf
  config is validated by Anomalib itself).
- Unit + integration + end-to-end tests, ruff-clean, GitHub Actions CI. The CI
  drives a real train → export → inference cycle end to end on a synthetic
  project.
- Honesty about what *can't* be validated in CI: full training runs need a real
  GPU and real datasets, so they are exercised locally and only smoke-tested
  synthetically here.

---

## GPU support matrix

| Task | GPU |
|---|---|
| classification | ✅ cu128 (Blackwell) |
| object_detection (YOLO) | ✅ cu128 |
| object_detection_rfdetr | ✅ cu128 |
| segmentation (PyTorch/SMP) | ✅ cu128 |
| anomaly_detection | ⬜ CPU (pinned to Anomalib 0.7 / Lightning 1.9) |

Inference is transparent about the real device: every `test` prints GPU/CPU.
Standard RF-DETR detection ONNX uses the CUDA-enabled ONNX Runtime package and
selects its CUDA provider when available; the compact RF-DETR ONNX remains CPU-only.
Segmentation in `--mode onnx` still runs on CPU because its environment ships
`onnxruntime` (not `-gpu`); it requests CUDA only when available and warns on
fallback instead of silently switching.

---

## Roadmap

- Linux/macOS support (the launcher is currently a Windows `.bat` and GPU wheels
  are pinned for native Windows CUDA).
- Model serving (ONNX-runtime / FastAPI endpoint).
- Anomaly detection on GPU (Anomalib Engine-API upgrade).
- RF-DETR instance-segmentation ONNX/OpenVINO inference (mask outputs).
