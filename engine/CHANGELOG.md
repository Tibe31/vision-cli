# Changelog

All notable changes to **Vision CLI** are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added
- **Pretrained RF-DETR ONNX export from the menu.** Export official detection
  variants without a project or trained checkpoint. Choose a variant, FP32,
  FP16, INT8, or compact CPU format, and an output path. INT8 uses supplied
  calibration images. Atto, Femto, and Pico support compact CPU export.
- **Dataset inputs stay out of artifacts.** Isolated training runs save automatic
  split membership as dataset-relative paths in `split.json`. Training,
  evaluation, calibration, and RF-DETR COCO conversion create linked input
  layouts in temporary storage and release them at command completion.
- **Per-run training and test artifacts.** Each training has a configuration
  snapshot and its own artifact directory. Each test of that run saves
  predictions and `timings.json` in a distinct inference directory.
- **Inference stage timing.** Test reports include preprocessing, model
  execution and postprocessing for all seven task types. The first forward
  pass is saved separately as warm-up. Evaluation and comparison reports also
  show stage averages where available.
- **ONNX precision options.** Export FP16 or static INT8 alongside FP32. INT8
  calibration uses the run's validation split, a supplied image folder, or
  preprocessed tensors.

- **Custom augmentations for object detection** (`albumentations:` in `config.yaml`):
  the section existed in the YOLO template but **nothing read it** — a user could
  describe a pipeline and it was silently ignored (and the package wasn't even
  installed). Installing albumentations alone would not have fixed it: Ultralytics
  builds a *hard-coded* list (`Blur`/`MedianBlur`/`ToGray`/`CLAHE` at `p=0.01`) inside
  `Albumentations.__init__` and never consults the config. The section is now a real,
  declarative pipeline in the same format the segmentation task already used
  (`name` + keyword arguments, nesting through `OneOf`/`Compose`), built by a shared
  `albumentations_builder` and injected into Ultralytics by
  `object_detection/albumentations_patch`. Mistakes fail loudly at startup instead of
  being dropped — including a mistyped *parameter*, which albumentations itself only
  warns about. For `-seg` models a geometry-changing transform is **refused**:
  Ultralytics updates only the boxes in that step, so the polygons would silently
  desync (geometric augmentation belongs in `hyperparameters`, which is mask-aware).
  A runtime check fails with an actionable message if a future Ultralytics version
  changes the internals the patch depends on.
- **`AGENTS.md` — onboarding sheet for contributors and AI agents**: the operational
  half the other docs don't cover — the three registries that are the sources of truth,
  the verification recipe per kind of change, the thirteen traps that already cost
  debugging time here (undeclared third-party imports, the PyTorch 2.6 `weights_only`
  flip, `Path("")` resolving to the CWD, namespace-package shadowing under `scripts/`,
  …), and an explicit list of what is *not* validated. Complements — does not repeat —
  README (what), ARCHITECTURE (why), CONTRIBUTING (how to contribute) and this
  changelog. Every command in it was executed before being documented.
- **`patience` — one early-stopping knob for every trainable task**: it used to
  exist only for Ultralytics YOLO, while RF-DETR exposed a bare
  `early_stopping: true/false` and classification and segmentation had no early
  stopping at all. Now every task takes the same key: **classification** stops
  after N epochs without an improved checkpoint (reusing `BestCheckpoint`'s own
  criterion), **segmentation** gets a Lightning `EarlyStopping` on the metric its
  checkpoint already monitors, **RF-DETR** maps it to `early_stopping_patience`
  (setting it also switches early stopping on) and **YOLO** keeps its native
  behaviour. Omitting it (or `0`) trains for all the epochs, so existing configs
  are unaffected. Templates and schemas updated; anomaly detection is excluded on
  purpose (PaDiM is a single-epoch feature extraction — there is nothing to stop
  early). Verified end to end: classification stopped at epoch 6/8 and
  segmentation at 2/8 once the validation metric stopped improving.
- **`ui` — Streamlit inference GUI** (menu 16 / `vision ui <commessa> [modello]
  [--port --run]`): upload an image and see the result visually — bounding boxes,
  instance polygons, a semantic mask overlay, the predicted class + probabilities,
  or the anomaly heat-map + score, depending on the task. It resolves the model
  and picks the run with the same discovery as `test`/`export-onnx` (a `compare`
  run works too), prefers the exported artefact (ONNX → OpenVINO → checkpoint),
  and launches `streamlit run` in the backend's env. The per-backend inference
  lives in a neutral `predictor.py` (`build_predictor` → `predict(image, conf)`,
  reusing that backend's `test.py` pre/postprocessing); the shared, unit-tested
  `ui_utils.py` does the drawing and `ui_app.py` is the thin Streamlit front-end.
  Covers **classification**, **object detection** (YOLO & RF-DETR), **segmentation**
  (semantic + instance) and **anomaly detection** (from the exported ONNX +
  metadata). `Backend.predictor` declares the per-backend module; Streamlit was
  added to the task envs. Also a **demo mode** (`vision ui --demo --backend
  yolo|rfdetr [--variant --task]`): run a COCO-pretrained model with no project
  or training (reuses the `demo` inference), and per-image latency (ms) is shown.
  (Blocking; Ctrl+C returns to the menu.)
- **`check-dataset` — dataset health check** (menu 15 / `vision check-dataset
  <commessa> [modello]`): validates a project's dataset for its task *before*
  training, so a broken dataset is caught in seconds instead of after a wasted
  GPU run. Reports blocking **errors** (missing/empty folders, malformed or
  out-of-range YOLO labels, un-normalised coordinates, polygon labels that
  aren't polygons, corrupt images when Pillow is available) and non-blocking
  **warnings** (images without labels, orphan labels, class-count vs config
  mismatch, non-PNG images the segmentation loader would drop, masks without an
  image). Logic lives in a pure, unit-tested `dataset_check.py`.
- **Test the exported OpenVINO IR** (`--openvino`, or a third choice in the
  interactive engine prompt): runs a run's `openvino_models/<stem>/<stem>.xml`
  via the OpenVINO runtime, reusing the same postprocessing as the checkpoint so
  the exported IR can be validated before edge deployment. Wired for
  **classification** (verified identical logits to PyTorch) and **RF-DETR
  detection** (a `_OpenvinoRFDETR` wrapper mirroring the ONNX one — verified
  identical detections to the checkpoint on a real image). `openvino` was added
  to those envs; the engine is picked from the `.xml` extension of
  `--model-path`. The test engine selection (checkpoint / ONNX / OpenVINO) is a
  single generic prompt driven by which artefacts a run actually has.
  **YOLO** OpenVINO is supported by wrapping the plain `mo`/`ovc` IR into the
  `*_openvino_model` layout Ultralytics expects (synthesised `metadata.yaml`
  from the project config) and letting Ultralytics run the OpenVINO backend
  (its own decode/NMS); **SMP segmentation** runs the IR via the OpenVINO
  runtime (a `run_inference_openvino` parallel to the ONNX path, verified within
  ~2e-3 of ONNX). ONNX/OpenVINO are now offered for every backend except RF-DETR
  *segmentation*.
- **Pick which trained model to test/evaluate**: `test` and `evaluate` now let
  you choose among **all** the models under a project's `models/` dir — every
  run, whether from a normal training or a `compare` — instead of silently using
  the project's single `ml_pipeline.yaml` entry (which meant a YOLO-vs-RF-DETR
  compare could only be tested as YOLO). Interactively they list the runs
  (newest first) when there is more than one; non-interactively a `--run <name>`
  flag selects one by run name or substring (e.g. `vision test 1942 st1 --run
  rfdetr_nano` finds `cmp_rfdetr_nano`). The chosen run's backend is inferred
  from the project family + checkpoint kind (`.pt` = Ultralytics, `.pth` =
  RF-DETR for the detection / instance-seg families; single-backend families
  keep their type), and its checkpoint is used while the dataset, classes and
  test folder stay the project's. Works for both detection and segmentation.
- **Test the exported ONNX, not just the base checkpoint**: after choosing which
  model to `test`, if it has an exported ONNX you can test that instead —
  interactively via a "base (checkpoint) or ONNX?" prompt, or non-interactively
  with `--onnx`. The `.onnx` is passed as `--model-path`, and each backend's test
  script consumes it: Ultralytics YOLO loads it natively, and the segmentation
  and **classification** scripts infer the engine from the extension.
  Classification gained ONNX-Runtime inference (identical output to PyTorch,
  verified to ~1e-9; `onnxruntime` added to its env). **RF-DETR detection** also
  gained ONNX testing: a small `_OnnxRFDETR` wrapper reproduces `RFDETR.predict`
  exactly — same preprocessing (to_tensor → resize → ImageNet normalize), the
  exported `dets`/`labels` fed through RF-DETR's official `PostProcess`, same
  score threshold — verified against the checkpoint on a real image (identical
  detections: same classes, boxes within 1px, scores to 3 decimals). So ONNX
  testing now covers every backend except RF-DETR *segmentation* (mask output,
  not handled yet). Model discovery was generalised to both artefact layouts — a
  run sub-dir (YOLO/RF-DETR) and a flat checkpoint file (classification / SMP
  segmentation) — and to the two ONNX naming conventions (`<run>_best.onnx` and
  `<name>.onnx`).
- **`convert-masks` command — reuse semantic-seg data for instance seg**: new
  menu entry (13) and subcommand `vision convert-masks <project> [model]
  [--class-values 1,2,3] [--min-area N] [--epsilon F] [--out DIR]`. Converts a
  PyTorch *semantic*-segmentation project's raster masks (`dataset/masks/`,
  0 = background) into YOLO-*instance*-segmentation polygon labels
  (`dataset/labels/`, one line per connected component: `<class> x1 y1 ...`
  normalised). This bridges the two formats so the same annotated data can feed
  a `yolo_segmentation` / `rfdetr_segmentation` project and be used with
  `compare` — closing the gap that made comparing instance-seg backends on a
  semantic-seg dataset impossible. Binary masks ({0, 255}) map to a single
  class 0 by default; a multi-class label palette is handled via
  `--class-values`. Pure, unit-tested helpers live in `mask_to_polygon.py`
  (class splitting is numpy-only and tested in the light env; the opencv contour
  path is covered where cv2 is available). Runs in the `segmentation` env.
  Validated on a real 51-image dataset (→ 255 instance polygons, all
  normalised). A one-shot `--to-project <name> [--type yolo_segmentation|
  rfdetr_segmentation]` (also offered interactively in the menu) does the whole
  bridge in a single command: it scaffolds a new instance-seg project, copies
  the images, writes the converted labels into it and sets `names`/`nc` — so a
  semantic-seg dataset becomes a ready-to-train / ready-to-`compare` instance-seg
  project with no manual copying. Validated end-to-end through the real CLI.
- **`remove-model` command**: new menu entry (14) and subcommand
  `vision remove-model <project> [model] [--keep-data] [--yes]` that removes a
  model from a project cleanly — it deletes the model's entry from
  `ml_pipeline.yaml` and (by default) its dataset folder and artifacts, instead
  of forcing a manual edit of `ml_pipeline.yaml`. Destructive, so it prints
  exactly what will be removed (with folder sizes) and asks for confirmation
  (`--yes` to skip in scripts); `--keep-data` removes only the registry entry
  and keeps the files. Handles the "folder already deleted by hand" case (it
  still cleans the ml_pipeline entry) and reminds the user to re-run the DVC
  save. `create_project.remove_model_entry()` holds the testable pipeline-edit
  logic. Verified end-to-end through the real CLI.
- **`compare` command — a model-selection decision tool**: new menu entry (12)
  and subcommand `vision compare <project> <model> --backends yolo11n,rfdetr_nano
  [--epochs N]`. Answers "which backend is better for *my* data?" by training
  several backends on the **same** labelled dataset and reporting the metrics
  that actually drive the choice — accuracy (mAP50/mAP50-95), inference latency
  (ms/image) and model size (MB) — plus a plain-language trade-off verdict
  ("+0.5 mAP but 16.8× slower and 22× larger → pick A for accuracy, B for
  latency/size"). Only same-family backends are comparable: object detection
  (YOLO box labels: `object_detection` vs `object_detection_rfdetr`) and
  YOLO-format segmentation (`yolo_segmentation` vs `rfdetr_segmentation`).
  Runs **sequentially by design** — two trainings on one GPU would contend for
  VRAM/compute and corrupt the timing; the report says so. Fairness is
  guaranteed by the shared, seeded auto-split (identical train/val split) and a
  shared `--epochs`. Each backend's `config.yaml` is generated from its task
  template with the dataset's `names`/`nc`, epochs and split seed injected (the
  project's config is restored afterwards). Results are printed and saved to
  `artifacts/<project>/<model>/compare/comparison.{md,json}` — which also fills
  the README's "Results" table. Pure helpers live in `compare_utils.py` (unit
  tested: model→type mapping, config generation, table + verdict); `evaluate`
  now records `inference_ms_per_image` in `metrics.json` (from Ultralytics' own
  speed for YOLO, a CUDA-synced timing loop for RF-DETR). Validated end-to-end
  on GPU through the real CLI (yolo11n vs rfdetr_nano on a synthetic dataset →
  full table + verdict; the project config is restored intact afterwards).
- **`compare` pre-flight validation**: `compare` now fails fast with a clear
  message *before* the long, GPU-heavy run, instead of crashing mid-training
  with a cryptic traceback. Two checks: (1) unusable model strings are rejected
  up front — notably `yolov5/yolov9/yolov10-seg`, since Ultralytics ships
  segmentation weights only for **v8 and v11** (`invalid_backend_reason` in
  `compare_utils`, unit tested); (2) the dataset must carry YOLO-format labels in
  `dataset/labels/` (box for detection, polygons for segmentation) — a PyTorch
  *semantic*-segmentation project (raster `masks/`, `type: segmentation`) is a
  different, non-comparable data format and now gets an explicit explanation
  rather than a degenerate no-annotation run + CUDA OOM. The interactive prompt
  also spells out that YOLO `-seg` is v8/v11 only.
- **RF-DETR instance segmentation in the training pipeline**: a new model type
  `rfdetr_segmentation` (menu: Segmentation → option 3) that trains, tests and
  evaluates RF-DETR segmentation models on your own data — previously RF-DETR
  segmentation was available only in the `demo`. It shares the
  `object_detection_rfdetr` env and scripts; the behaviour switches to the
  `RFDETRSeg*` variants and mask I/O based on the config `model` field
  (`rfdetr_seg_nano|small|medium|large`). Labels are authored as YOLO-seg
  polygons; `yolo_coco` already carries them through to COCO segmentation via
  supervision (no converter change needed). Inference writes YOLO-seg polygon
  labels + mask-annotated images; `evaluate` reports **mask mAP** (supervision
  `MeanAveragePrecision` with `MASKS`, GT polygons rasterised to masks). The
  registry, config schema (shared RFDETR schema, seg variants added), template,
  `ml_pipeline` blueprint and project scaffolding were extended accordingly.
  Verified end-to-end on GPU through the real CLI: train (monitor
  `val/segm_mAP_50_95`) → ONNX export → auto-evaluate (mask mAP50 0.83 on the
  synthetic set) → test producing correct YOLO-seg polygon labels.
  Also fixed a latent bug in the RF-DETR test flow: the CLI copies a validation
  split (with an `images/` subfolder) into the test folder, but `test.py`
  looked for images only at the top level — it now falls back to
  `<images_path>/images/`, so `vision test` works for both RF-DETR detection and
  segmentation. The RF-DETR resolution schema check was relaxed (the required
  divisor is `patch_size * num_windows`, which differs per variant — 32 for
  detection, 12/24 for segmentation); RF-DETR validates it at train start with a
  clear message, so the schema only requires a positive integer.
- **`demo` command — try a COCO-pretrained model on any images, no project
  needed**: new menu entry (11) and subcommand `vision demo --task
  detection|segmentation --backend yolo|rfdetr --variant V --images DIR
  [--conf X]`. A 2×2 playground: pick a **task** (object detection or instance
  segmentation) and a **backend** (Ultralytics YOLO or RF-DETR), point it at a
  folder, and get annotated images with real COCO class names (person, car,
  dog, ...) — the pretrained weights are auto-downloaded on first use, no
  training or config.yaml required. Segmentation uses `-seg` YOLO models /
  `RFDETRSeg*` variants and draws masks. YOLO uses Ultralytics' own
  annotation; RF-DETR reads `detections.data["class_name"]` (RF-DETR resolves
  the sparse COCO ids itself, no manual mapping) and adds a supervision
  `MaskAnnotator` for segmentation. GPU by default, device printed. Verified
  end-to-end through the real CLI on Ultralytics' sample `bus.jpg` for all four
  combinations: YOLO-det "4 persons, 1 bus"; YOLO-seg "4 persons, 1 bus, 1 stop
  sign" with masks; RF-DETR-det bus/person/tie; RF-DETR-seg 5 masks
  (1080×810) with correct COCO names. Standalone from the project registry
  (just an env+script per backend). The RF-DETR demo prints the per-image
  inference time (CUDA-synchronised for an honest number) plus a final average;
  the YOLO demo already shows Ultralytics' native per-image timing.
- **Automatic post-training evaluation**: after every successful training the
  CLI now runs the task's quantitative evaluation on the validation split
  automatically, so real metrics (and the `metrics.json` report) land in
  `artifacts/<c>/<m>/metrics/` at the end of each run with no extra step —
  the freshly saved checkpoint is the newest one and the auto_split val split
  is the natural benchmark. Skippable with `--no-evaluate`; a failed training
  (non-zero exit) skips it; task types without an evaluate flow (anomaly) are
  skipped silently. Inference (`test`) intentionally stays metrics-free: it
  runs on arbitrary, possibly unlabelled folders — use `evaluate` for
  measurements on labelled splits.
- **`evaluate` command — real quantitative metrics per task**: new menu entry
  (10) and subcommand `vision evaluate <commessa> [modello] [--model-path P]
  [--split val]` that measures a trained model on a **labelled** split and
  saves a `metrics.json` report under `artifacts/<c>/<m>/metrics/` (plus a
  printed table). Per task: object_detection / yolo_segmentation run the
  official Ultralytics validation (`YOLO.val` → mAP50, mAP50-95, precision,
  recall; mask metrics too for `-seg` models); object_detection_rfdetr
  computes mAP50/75/50-95 with supervision's `MeanAveragePrecision` (GT from
  the YOLO labels, predictions at near-zero threshold, COCO→YOLO class
  remapping); segmentation reports dataset-wise and mean per-image IoU/Dice
  (empty-vs-empty counted as perfect, threshold configurable); classification
  reports accuracy, per-class precision/recall/F1, confusion matrix and — for
  binary — ROC AUC with the F1-optimal threshold. The evaluate scripts are
  non-interactive by design (newest checkpoint unless `--model-path`), so the
  flow is scriptable/CI-ready. `anomaly_detection` is excluded: anomalib's own
  test stage already reports AUROC/F1 (the CLI explains this). Registry gains
  the `evaluate` field; a test enforces that every task except anomaly
  declares an evaluate script. Validated end-to-end through the real CLI for
  all four flows, including a counter-test proving the RF-DETR metric
  pipeline: a poor 1-epoch checkpoint scores mAP 0.0, retraining with 6 epochs
  scores mAP 1.0 on the synthetic set.
- **Config schema validation (pydantic)**: every project `config.yaml` is now
  validated against a per-task schema (`scripts/config_schemas.py`) by the CLI
  *before* provisioning/launching the task environment, killing the worst
  config failure mode — a typo'd key (`epoch` vs `epochs`) or wrong type being
  silently ignored while the run proceeds with defaults. Unknown keys are
  rejected with a "did you mean" suggestion; errors are path-qualified
  (`model.input_shape: ...`) and value-checked (segmentation `input_size`
  multiple of 32, RF-DETR variant/resolution, `nc` vs `names` count, positive
  epochs/batch/lr...). Every task template is pinned to its schema by a test,
  so templates and schemas cannot drift apart. `anomaly_detection` is
  intentionally not covered (its config is anomalib's own OmegaConf schema,
  validated by the library). Degrades gracefully (skip + warning) if pydantic
  is missing. Verified live through the real CLI: a corrupted config is
  refused in ~a second with pointed messages, a valid one trains end-to-end;
  the existing commessa 111 config validates unchanged.
- **Non-interactive mode (scriptable CLI) + e2e smoke in CI**: every command
  can now run without a human at the keyboard, while the interactive menu
  stays the default and unchanged. The rule: passing ``modello`` on the
  command line (``vision train 1230 st1``, ``vision test 1230 st1 [flags]``)
  selects the model **by name** from ml_pipeline.yaml and suppresses every
  prompt — missing flags fall back to defaults. New ``test`` flags:
  ``--conf-thres/--threshold``, ``--model-path`` (skips the interactive
  checkpoint selection; supported by all five task test scripts),
  ``--input-size`` and ``--mode pytorch|onnx`` (segmentation). In interactive
  use nothing changes: prompts appear exactly as before when a value is
  missing. On top of this, a new ``e2e-smoke`` CI job (manual + weekly — the
  task env downloads the ~2.7 GB pinned torch wheel, cached between runs)
  generates a synthetic classification project and drives a real
  train → ONNX export → inference cycle through the actual CLI, proving the
  platform works end to end, not just that unit tests pass.
- **`export-dataset` CLI command (YOLO → COCO)**: new menu entry (9) and
  subcommand `vision export-dataset <commessa>` that converts a project's
  YOLO-labelled dataset (`dataset/{images,labels}`) into a flat COCO folder
  (images + `_annotations.coco.json`) under `artifacts/<commessa>/<modello>/
  coco_export`, ready to share or import into Roboflow / RF-DETR / other COCO
  tooling. Reuses the same `supervision`-based converter as the RF-DETR training
  path (`yolo_coco.export_coco`), so YOLO labels remain the single source of
  truth. Runs in the `object_detection_rfdetr` env (which provides
  `supervision`).
- **RF-DETR object-detection backend**: a second, pluggable object-detection
  backend alongside Ultralytics YOLO. When creating a new project the CLI now
  asks, after "Object detection", to pick the backend — `1. Ultralytics (YOLO)`
  or `2. RF-DETR (Roboflow, transformer)` — mirroring the existing segmentation
  sub-menu. RF-DETR maps to the new model type `object_detection_rfdetr` with its
  own uv env (`engine/envs/object_detection_rfdetr`, `rfdetr[train]` on the
  cu128 torch build for Blackwell GPU) and its own train/test wrappers under
  `engine/scripts/object_detection_rfdetr/`. Labels are still authored in YOLO
  format: `yolo_coco.py` converts the auto-split YOLO dataset to the RF-DETR
  (roboflow) COCO layout before training via Roboflow's `supervision`
  (`DetectionDataset.from_yolo(...).as_coco(...)`, already a dependency of
  `rfdetr`); the model variant is chosen in `config.yaml`
  (`model: rfdetr_nano|small|medium|large`). Inference converts the
  predicted 1-based COCO category ids back to YOLO classes and writes annotated
  images + YOLO `.txt` labels, matching the Ultralytics wrapper's output contract
  so the two backends are interchangeable downstream. The wrappers force UTF-8 on
  the console streams so RF-DETR's Unicode metric tables do not crash on the
  Windows cp1252 codepage. Validated end-to-end on `CUDA:0 (RTX 5060)`: synthetic
  train → `checkpoint_best_total.pth` → ONNX export, then inference producing
  correctly-classed YOLO labels. The existing ONNX→OpenVINO→INT8 path already
  handles RF-DETR unchanged (verified end-to-end): `mo` converts the RF-DETR
  ONNX — deformable-attention graph included — to IR, and the quantization
  calibration's ImageNet normalization exactly matches RF-DETR's input
  (`means=[0.485,0.456,0.406]`, `stds=[0.229,0.224,0.225]`), so INT8 calibration
  is accurate.

### Changed
- **The end-to-end CI smoke now covers every task, not just classification**: a
  job matrix (one runner per task, `fail-fast: false`) generates a tiny synthetic
  project through the real `create_project` scaffold and drives the actual CLI
  through `check-dataset` → `train` (+ automatic evaluation) → `test`, then
  asserts a checkpoint and inference output exist. `tests/e2e/make_project.py`
  replaces `make_classification_project.py` and can build a project for any of
  the seven task types. This is the layer that catches what unit tests
  structurally cannot — and it immediately found four real bugs (below).
- **Runtime UX is now in English** (English-only; no i18n infrastructure): the
  interactive menu, every prompt, all `print`/error messages across the CLI and
  the task scripts, and the Streamlit UI labels were translated from Italian, so
  the tool is usable by non-Italian speakers (the README and docs already were).
  `commessa`/`modello` remain as internal identifiers (variable names, CLI
  positional names, path segments) — only display text changed; user-facing
  wording now says "project"/"model".
- **Single source of truth for CLI commands**: the subcommands, the
  `args.command` dispatch and the interactive menu (text + actions) were three
  parallel lists that had to be kept in sync. They are now derived from one
  `COMMANDS` registry of `Command` records (name, help, menu key/label, argparse
  `configure`, parsed-args `run`, no-arg menu `handler`). Adding or changing a
  command touches one place. No behavioural change to the CLI surface.
- **Unified ONNX export behind the backend registry**: the standalone
  `export-onnx` no longer goes through a monolithic script and a fragile stdout
  handshake (`"modello type"` / `"xml;name"`). Each backend now declares an
  `export.py` (`Backend.export`), and the CLI resolves the model in-process and
  picks the checkpoint with the **same run discovery used by `test`/`evaluate`**
  — so a `compare`-produced RF-DETR run inside a YOLO project is exportable too.
  `export_onnx_model.py` (the monolith) is removed.

### Fixed
- **`test` never auto-filled the test folder** (found by the new per-task e2e):
  `new` scaffolds an empty `test_folder`, but the auto-fill only ran when the
  folder was *missing*, so it never triggered and inference failed with "no
  images found" unless the user had populated it by hand. An **empty** folder now
  counts as missing. The copy also takes the images from `<split>/images` for the
  paired layouts (detection/segmentation) instead of the split root — Ultralytics
  rejects a directory whose images sit one level down.
- **The segmentation validation split was looked up in the wrong place**: the
  object-detection/classification splitters write to `<project>/tmp_split`, the
  segmentation one to `<project>/dataset/tmp_split`. `test` only checked the
  former, so segmentation never found its split; both are now checked.
- **Segmentation `test` prompted for the inference engine in scripted runs**,
  aborting with an `EOFError` under CI or any piped invocation. It now defaults
  to the checkpoint engine when there is no console (and on `EOFError`), while
  the interactive prompt is unchanged.
- **Segmentation inference ignored the paired-folder layout**: it globbed images
  only at the top level, so a test folder seeded from a validation split
  (`images/` + `masks/`) yielded zero images. It now falls back to
  `<path>/images/`, matching the RF-DETR wrapper.
- **A failing anomaly test stage silently cost the ONNX export**: in the anomaly
  trainer the post-fit `trainer.test()` was unguarded, so an error there aborted
  the script before `_copy_onnx_artifacts` — leaving a correctly trained
  checkpoint but an empty `onnx_models/` (and therefore no model for the UI). The
  test stage only *reports* metrics, so it is now wrapped: a failure warns and
  the ONNX export still runs.
- **The anomaly UI predictor was missing `onnxruntime`**: it is imported lazily
  inside `build_predictor`, so neither the test suite nor an import smoke test
  caught it — the same undeclared-dependency class as the `openvino` gap.
  Declared in the anomaly env; the UI predictor is now verified end to end
  (score + heat-map on a real exported model).
- **Anomaly detection could not load its own checkpoints on PyTorch 2.6+**
  (`UnpicklingError: Weights only load failed … GLOBAL omegaconf.dictconfig.
  DictConfig`): PyTorch 2.6 flipped `torch.load`'s `weights_only` default to
  `True`, and anomalib 0.7 restores Lightning checkpoints with a bare
  `torch.load()`. Allowlisting the globals is not viable (the OmegaConf metadata
  embeds `typing.Any`, which `add_safe_globals` rejects), so a small
  `torch_compat` shim restores the pre-2.6 default in the anomaly wrappers only —
  safe here because those checkpoints are produced by this platform's own
  training. Verified end to end: `test` now runs and reports image_AUROC 0.939 /
  image_F1 0.943 on a real project.
- **Anomaly detection `test` failed on the empty scaffold test folder** ("Found 0
  normal_test images"): the CLI always passes `artifacts/<c>/<m>/test_folder` as
  the images path, and the wrapper accepted it merely because the directory
  existed — but the scaffold creates it empty and anomaly detection never
  auto-populates it (`needs_test_folder=False`), so it overrode the project's
  real test dir. The folder is now used only when it actually contains images;
  otherwise the wrapper warns and falls back to the config's test dir (verified:
  51 test images load instead of crashing).
- **Anomaly detection read the dataset from the wrong path** ("Found 0 normal
  images"): the wrappers normalised the dataset location into
  `config.dataset.path`, but anomalib reads `config.dataset.root` for the
  `folder` format (it uses `path` only for mvtec/btech/…). The template's
  relative `./data/<project>/<model>/dataset` was therefore resolved against the
  current working directory — one `data/` level short of the real root. Both keys
  are now set (train and test), and the template documents that these paths are
  normalised at runtime. Verified: the datamodule now loads the project's 554
  train / 51 test images.
- **Anomaly detection train/test crashed on a missing `openvino`**: anomalib 0.7
  imports `openvino.runtime` at import time (`utils.callbacks` → `deploy`) but
  does not declare `openvino` as a dependency — the same class of gap already
  patched for `scikit-learn`/`requests`. `openvino>=2023.3,<2025` is now pinned in
  the anomaly env (the `openvino.runtime` namespace is gone in 2025+). A stray
  `scripts/openvino/` directory (a leftover `__pycache__` from before the
  `openvino/`→`openvino_export/` rename) also masked the real error as a
  confusing "No module named 'openvino.runtime'", and was removed.
- **Stale auto-populated test folder**: `test` copies the validation split into
  `artifacts/<c>/<m>/test_folder` when it is missing, but only then — so after a
  re-training with a different split, inference silently ran on the *old* images.
  The auto-fill now drops a marker file and refreshes the folder from the latest
  split on the next `test`; a user-provided test folder (no marker) is never
  touched.
- **OpenVINO YOLO test leaked a temp dir**: wrapping the plain IR into the
  `*_openvino_model` layout created a `tempfile.mkdtemp()` that was never removed
  (one per test). It is now cleaned at process exit via `atexit`.
- **Robustness**: the interactive menu no longer crashes on a closed stdin
  (EOF is handled as a clean exit), and the classification ONNX export uses
  `torch.load(..., weights_only=True)` like every other checkpoint load.
- **`export-onnx` now supports RF-DETR**: the standalone ONNX export (menu 6 /
  `vision export-onnx`) rejected `object_detection_rfdetr` and
  `rfdetr_segmentation` projects with "tipo non supportato" — RF-DETR only got an
  ONNX as a side-effect of training, so re-exporting from a `.pth` checkpoint was
  impossible. It now lists the run checkpoints (`.pth`) and exports via
  `RFDETR.from_checkpoint(...).export(...)` (the variant is inferred from the
  checkpoint), naming the result `<run>_best.onnx` so it stays discoverable by
  the model picker.
- **INT8 quantization on an empty/missing calibration set no longer scans the CWD**:
  when a project had no `dataset/val` (or `tmp_split/val`) the OpenVINO export
  passed an empty `--val_dataset`, and `Path("").rglob(...)` resolved to `.` —
  silently calibrating INT8 on every image under the working directory. The CLI
  now skips quantization with a clear message (the FP16 IR is already usable) and
  the quantizer aborts on an empty/missing path or zero images.
- **Task subprocesses couldn't find console scripts bundled in their own venv**:
  the CLI launches each task's interpreter directly instead of *activating* its
  venv (as the old `.bat` flow did), so a task that shelled out to a console
  script installed in its environment (`dvc`, `mo`/`ovc`, …) failed with a
  "file not found" because the venv's `Scripts`/`bin` dir wasn't on `PATH`.
  `cli_utils._task_env` now prepends the resolved interpreter's directory to
  `PATH` for every task launched via `run_in_env`/`run_capture` — the same
  result activation would give — fixing the whole class of failures at the root.
- **OpenVINO export failed with "file not found" running `mo`**: the ONNX→IR
  export shelled out to the `mo` Model Optimizer CLI. That worked under the old
  `.bat` orchestration (which *activated* the task venv, putting its `Scripts/`
  on PATH), but the Python CLI launches each task's venv interpreter **directly**
  without activation, so the bundled `mo.exe` was no longer on PATH and
  `export-openvino` aborted with `[WinError 2] The system cannot find the file
  specified`. It now converts through the OpenVINO Python API
  (`openvino.convert_model` + `save_model`, fp16-compressed IR as `mo` produced) —
  no external CLI, so it is immune to the PATH issue and also future-proof (`mo`
  is deprecated and slated for removal). Verified end-to-end on a real YOLO ONNX
  (`.xml` + `.bin` produced).
- **RF-DETR ONNX export dumped the entire ONNX graph to the console**: the
  export ran with `verbose=True`, printing hundreds of illegible `%node : ...`
  lines. It now passes `verbose=False` (also quiets torch.onnx/export logging to
  "error"); the concise "Conversione ONNX completata" line remains.
- **Noisy RF-DETR evaluation output**: the evaluate step spammed deprecation
  `FutureWarning`s and informational rf-detr WARNING logs (DINOv2 backbone not
  loaded — expected when finetuning — and "not optimized for inference"). These
  are now silenced (`LOG_LEVEL=ERROR` set before import + a FutureWarning
  filter); real errors still surface. Note: RF-DETR is intentionally left
  un-"optimized for inference" — `optimize_for_inference` would run it in FP16
  while Ultralytics YOLO is timed in FP32, making the `compare` latency
  apples-to-oranges.
- **`compare` left the project's `metrics/` holding a throwaway backend's
  numbers**: each backend reuses the per-model `evaluate`, which writes
  `metrics/metrics.json` (and YOLO a `metrics/val_run/`); after a comparison the
  project's `metrics/` was left describing the last `cmp_*` run, not its real
  model, next to the correct `compare/` report. `compare` now snapshots and
  restores `metrics/` (like it already does for `config.yaml`) and removes a
  `val_run/` it created. It also deletes any stale `metrics.json` **before** each
  backend's evaluate, so a failed evaluate can't have the previous backend's
  numbers misread as the current one's.
- **Pretrained base weights cluttered the repo root and re-downloaded per
  project**: Ultralytics downloads a bare weight name (e.g. `yolov5n.pt`) into
  the current working directory — for the CLI, the repo root next to
  `vision.bat` (the old `.gitignore` merely hid them with `/*.pt`). YOLO
  training and the YOLO `demo` now load the model with the working directory set
  to a shared cache (`data/pretrained/`, new `PATHS["pretrained"]`), so each base
  is downloaded **once** there and reused across every project. A working-dir
  switch (`pretrained_cache.cache_cwd()`) is used rather than an absolute path on
  purpose: Ultralytics' legacy `yolov5n` -> `yolov5nu` remap only fires for bare
  names, so an absolute `.../yolov5n.pt` would break the download. RF-DETR already
  caches its weights outside the repo (torch hub), so it was unaffected.
- **`compare` trained each backend for a different number of epochs**: without an
  explicit `--epochs`, `compare` left each backend on its own template default
  (YOLO 2 vs RF-DETR 50), so the "comparison" pitted a 2-epoch YOLO against a
  50-epoch RF-DETR — meaningless. It now uses a single shared epoch count for
  every backend: `--epochs` if given, otherwise a prompt (menu) / a documented
  default (`DEFAULT_COMPARE_EPOCHS = 50`, scripted), printed up front. Fairness
  is now enforced on epochs as well as on the seeded train/val split.
- **Legacy YOLOv5 model names (`yolov5n`, `yolov5s`, …) failed to load**:
  Ultralytics resolves bare stems for most families (`yolo11s`, `yolov8n`,
  `yolov10n`), but the legacy YOLOv5 names only download when given the `.pt`
  suffix — which is also what triggers the `yolov5n` -> `yolov5nu` remap. The
  detection/YOLO-seg training wrapper passed the config `model` string verbatim
  to `YOLO()`, so `model: yolov5n` (and `compare --backends yolov5n,…`) aborted
  with `FileNotFoundError: 'yolov5n' does not exist`. `object_detection/train.py`
  now appends `.pt` to any extensionless model name (harmless for the others,
  `.yaml`/`.pt`/paths left as-is), so all YOLO generations train uniformly.

### Changed
- **Unified dataset splitter**: object detection, classification and
  segmentation each shipped their own auto-split implementation (plus a
  fourth, broken standalone CLI in `segmentation/split_dataset.py` that
  imported a non-existent module) with diverging semantics — the root cause of
  the "auto-split trains on the wrong folder" bug class. `scripts/data_splitter.py`
  now hosts a single partitioning engine with two layout adapters (paired
  ``images``+companion folders; stratified class folders) and one thin entry
  point per task with the existing call signatures. Unified guarantees, now
  shared by every task: **deterministic splits** (seeded, `auto_split.seed`,
  default 42 — OD and classification were previously unseeded, so every run
  produced a different split), **never-empty validation split** when the val
  ratio is > 0 (segmentation could previously produce an empty val on small
  datasets and crash the datamodule), and **fresh output directory** on every
  run (segmentation previously copied over a stale split, mixing runs).
  Covered by 13 new unit tests and re-validated end-to-end on GPU for all
  three task families (segmentation, classification, RF-DETR).
- **Lint-clean codebase + lint gate in CI**: fixed all 126 outstanding ruff
  violations across the legacy scripts (import order, dead variables, legacy
  `typing.List`, whitespace) and added a `lint` job to the CI workflow. Fixed
  the pre-commit `files` patterns, which were resolved against the monorepo
  git root and never matched `engine/scripts` (the hooks were effectively
  disabled). Removed the dead `parse_yaml.py` shim and its PATHS alias;
  `dvc_add_safe.py` derives the `.gitignore` path from the target instead of
  the CWD.
- **`yolov5_segmentation` → `yolo_segmentation` (renamed + made functional)**: the
  old model type was misleadingly named (any Ultralytics generation works, not just
  v5) and was actually non-functional — no `data/templates/yolov5_segmentation/`
  config and no `ml_pipeline.yaml` blueprint, so scaffolding failed. Renamed to the
  version-neutral `yolo_segmentation` across the registry, CLI menu, project
  scaffolding, and ONNX export, and made it work: added a proper template
  (`model: yolo11s-seg`, YOLO-polygon labels) and an `ml_pipeline.yaml` blueprint.
  It reuses the `object_detection` wrappers/env and stays clearly distinct from the
  PyTorch `segmentation` task (masks + ImageNet norm vs YOLO polygons + `zero_one`).
  Verified: scaffolding a `yolo_segmentation` project now succeeds end-to-end. Also
  documented the interchangeable YOLO versions/sizes (v5/v8/v9/v10/v11, n→x) in the
  `object_detection` config template — switching is config-only, no code changes.
- **Model-aware OpenVINO INT8 calibration**: `quant_openvino.py` always
  normalised the calibration set with ImageNet mean/std. That is correct for
  segmentation and RF-DETR (which feed `[0,1]` + ImageNet mean/std) but wrong for
  classification and Ultralytics YOLO (which feed `[0,1]` only), so their INT8
  statistics were collected on unrealistic inputs. The normalization is now a
  per-model-type property (`Backend.calib_normalization` in the registry:
  `zero_one` for classification / object_detection / yolo_segmentation,
  `imagenet` for segmentation / object_detection_rfdetr); `cmd_export_openvino`
  resolves the model type from `ml_pipeline.yaml` and passes `--normalization`
  to the quantizer. Both profiles validated end-to-end (ONNX→IR→INT8).
- **openvino_quant env uses CPU torch**: the quantization env pinned torch from
  the cu118 index (~2.7 GB) but `quant_openvino.py` uses torch/torchvision only
  for CPU data loading of the calibration set — the quantization itself runs on
  CPU via nncf/OpenVINO. Switched to the CPU torch build from PyPI
  (`torch==2.7.1` / `torchvision==0.22.1`), dropping the cu118 index: same
  behaviour, ~10× smaller download, and no dependency on a CUDA build that never
  ran on the GPU anyway.

### Fixed
- **RF-DETR inference on RGBA / non-RGB images**: passing an image *path* to
  `RFDETR.predict` let RF-DETR's loader keep an alpha channel, so a 4-channel
  (RGBA) PNG raised `ValueError: ... must be ... 3 channels ... Received tensor
  with shape (4, H, W)` and aborted the whole run mid-folder. The demo, test
  and evaluate scripts now feed `predict` an explicit 3-channel RGB image
  (converting the already-loaded frame), so RGBA/palette/grayscale inputs work.
- **Inference reports the real compute device (no more silent CPU fallback)**:
  every inference (`test`) now prints whether it runs on GPU or CPU. The
  segmentation ONNX path requested `CUDAExecutionProvider` but the env ships
  CPU-only `onnxruntime`, so onnxruntime silently fell back to CPU — the run
  looked GPU-accelerated but was not. It now requests the CUDA provider only
  when actually available and prints an explicit warning on CPU fallback
  (suggesting `onnxruntime-gpu`); the PyTorch/YOLO/RF-DETR paths print the
  resolved device too. Behaviour unchanged, visibility fixed. (To actually
  accelerate ONNX segmentation inference, add `onnxruntime-gpu` to that env.)
- **Segmentation auto-split now feeds the training** (found in a full-repo
  audit): with the default template the split was written to
  `dataset/tmp_split/` but the datamodule always loaded `dataset/{train,val,test}`
  — so auto-split trained on missing/stale folders. `split_dataset` now returns
  the split dir and the trainer uses it as `splits_dir`; `source_dir` semantics
  fixed (empty = the dataset folder the scaffold creates; the template pointed
  to a non-existent `dataset/<modello>/images`). Dead `train_dir`/`val_dir`
  variables removed. Validated end-to-end on GPU (auto-split → train → ONNX).
- **Segmentation trains without a test split and with `num_workers: 0`**: the
  datamodule required a populated `dataset/test` even though `fit` never uses
  it (now optional), and passed `persistent_workers=True` unconditionally,
  which raises `ValueError` with `num_workers: 0`.
- **Segmentation config `lr` was silently ignored**: `configure_optimizers`
  hardcoded `lr=2e-4`; the value from `training.lr` is now used (and stored in
  the checkpoint hparams). DiceLoss is instantiated once instead of per step.
- **Segmentation training no longer blocks on augmentation preview windows**:
  `show_augmentation_samples` opened 5 `plt.show()` windows to close by hand
  (hanging headless runs); it now saves a single preview PNG under the model's
  `logs/` dir, matching the classification behaviour.
- **Segmentation ONNX filename reflects the trained model**: the export
  hardcoded `unet_resnet34_...` regardless of the configured
  architecture/backbone (default is `fpn`!). The name is now built from config,
  the trainer locates the produced file by glob instead of duplicating the
  naming logic, and the checkpoint path is passed absolute (the old
  `relpath` + `[3:]` sanitizer broke with a custom `VISION_DATA_ROOT`).
- **Export menus are visible again**: `run_capture` captured stderr too, hiding
  the interactive model-selection menus (printed on stderr) of the ONNX/OpenVINO
  export flows while the process silently waited for input — a regression from
  the BAT→Python port (`FOR /F` captured stdout only). stderr now stays on the
  console.
- **Classification test works with named class folders**: ground-truth labels
  were derived with `int(folder_name)`, crashing on non-numeric class names
  (`cane`/`gatto`); folders are now mapped alphabetically to indices, mirroring
  ImageFolder's training-time assignment. ONNX metadata now reports the metrics
  of the epoch actually saved (accuracy/loss baselines were tracked
  independently and could mix epochs), and `torch.load` uses
  `weights_only=True`.
- **Test suite green**: `test_quantization` was stale (asserted a filename the
  quantizer never wrote and mocked a pre-rewrite OpenVINO API) — rewritten to
  run the real pipeline on a minimal real IR model, parametrized over both
  calibration profiles; the artifact-flow tests injected registry-era-removed
  PATHS keys and now reference the mocks directly. 33 passed, 0 failed.
- **Ultralytics ONNX export no longer hangs on `onnxruntime-gpu` AutoUpdate**:
  when CUDA is present, Ultralytics' ONNX export requires `onnxruntime-gpu` and,
  if missing, tries to pip-install it at runtime — which hangs offline / on a
  flaky network (seen exporting a YOLO-seg model). The env already pins CPU
  `onnxruntime` + `onnxslim`, which are enough. Set `YOLO_AUTOINSTALL=false`
  before importing ultralytics in the object_detection train/test wrappers so no
  runtime install is ever attempted; the export still simplifies via onnxslim on
  CPU onnxruntime. Validated: `yolo_segmentation` trains on `CUDA:0 (RTX 5060)`,
  exports ONNX, and inference writes YOLO-segmentation polygon labels.
- **RF-DETR class names accept dict or list form**: the YOLO→COCO converter and
  the inference class-name lookup assumed `names` was a `{id: name}` dict and
  broke on the list form (`names: [cane, gatto]`) or numeric string keys. Both
  forms are now handled. (Class ids in the YOLO `.txt` labels are always
  integers; `names` only maps them to human-readable labels for display.)
- **labelImg env on Windows**: `labelImg` pulled `PyQt5-Qt5` unpinned, which
  resolved to 5.15.19 — a version with no Windows wheel — so `uv sync` for the
  `labelimg` env failed. Pin `pyqt5==5.15.2` + `pyqt5-qt5==5.15.2` (the last
  release with a `win_amd64` wheel). Verified PyQt5 and labelImg import and
  `labelImg.exe` is present.

### Changed
- **Faster classification training**: the PyTorch classifier loaded data with
  `num_workers=0`, so image decoding + augmentation ran single-threaded on the
  main process and starved the GPU (slow training despite CUDA being used). Add
  parallel data loading (`num_workers`, default 4, configurable in
  `config.yaml`) with `pin_memory` + `persistent_workers`, non-blocking host→
  device transfers, and `cudnn.benchmark` for the fixed input size.
- **Object detection env on CUDA 12.8 (Blackwell GPU)**: the `object_detection`
  env let Ultralytics pull the CPU torch build from PyPI, so YOLO training ran
  on CPU. Pin `torch==2.8.0` / `torchvision==0.23.0` from the cu128 index and
  align to Python 3.11 (same as the classification & segmentation envs, sharing
  the cached cu128 wheels) so Ultralytics uses the Blackwell GPU. Validated: a
  synthetic YOLO training runs on `CUDA:0 (RTX 5060)` and exports ONNX.
- **Segmentation env on CUDA 12.8 (Blackwell GPU)**: switched the
  `segmentation` env from the cu118 PyTorch index to cu128 so it uses modern
  Blackwell GPUs (e.g. RTX 5060) natively instead of falling back to CPU.
  Aligned to `torch==2.8.0` / `torchvision==0.23.0` / Python 3.11 (same as the
  classification env, so they share the cached cu128 wheels); dropped the unused
  `torchaudio`. Segmentation code is unchanged. Validated: env syncs, the stack
  imports, and an `smp` FPN/ResNet34 model runs a forward+backward pass on the
  GPU.
- **Classification ported from TensorFlow to PyTorch**: rewrote
  `classification/{train,test}.py`, `model/image_classification_model.py` and
  the `utils/` helpers on PyTorch + torchvision (MobileNetV2 transfer learning).
  TensorFlow 2.10 is the last release with native Windows GPU support and only
  covers CUDA 11.2 / Ampere-era GPUs, so it cannot use modern Blackwell hardware
  (e.g. RTX 5060); the PyTorch `object_detection`-style cu128 wheels give native
  Windows GPU. Public behaviour preserved: class-folder datasets, optional
  auto-split, balanced class weights, dual-metric best checkpoint, ONNX export
  with best val loss/accuracy metadata, and unchanged CLI signatures. ONNX
  export is now native `torch.onnx` (in-process), so classification no longer
  depends on the `onnx_converter` env / `tf2onnx`. The `classification` env is
  now `torch==2.8.0` + `torchvision==0.23.0` (cu128) + numpy/opencv/pillow/
  scikit-learn/matplotlib/onnx, Python 3.11. Checkpoints are single `.pt` files
  (were TF SavedModel dirs); `config.yaml` template cleaned accordingly.
- **Standalone ONNX export** (`onnx_export/export_onnx_model.py`, menu 6):
  `convert_classification` now exports a `.pt` checkpoint via `torch.onnx`
  (was tf2onnx on a SavedModel), and `convert_object_detection` uses Ultralytics
  `YOLO.export` (the vendored `object_detection/export.py` it called was removed
  in the YOLOv5→Ultralytics migration).

### Added
- **Clear model/config validation in the CLI**: before launching a task,
  `cmd_train`/`cmd_test` now check that the selected model's `config.yaml`
  exists and, if not, print an actionable message instead of letting the task
  die with a cryptic `FileNotFoundError`. It specifically detects the common
  case where a model folder was renamed but the `model` field in
  `ml_pipeline.yaml` was not updated (the pipeline builds all paths from
  `model`, so it must match the folder name), and lists the available model
  folders. Covered by `tests/test_cli.py`.
- **Backend registry** (`scripts/backends.py`): a single declarative table
  mapping each model type to its orchestration metadata — the uv environment,
  the train/test scripts, and per-type UI quirks (confidence flag, whether the
  test flow needs a test folder, whether it accepts `--input-size`). The CLI
  now drives train/test/export from this registry instead of the per-type
  `PATHS["<type>_train"]` lookups + scattered `if model_type == …` branches;
  the `*_train`/`*_test` keys were removed from `config_paths.py` and
  `resolve_env_for_model_type` moved to `backends.env_for`. Adding a task is now
  a single registry entry. Covered by `tests/test_cli.py`.
- **Unified Python CLI** (`scripts/cli.py` + `scripts/cli_utils.py`): a single,
  testable launcher that replaces the per-task `scripts/bat/*.bat` orchestration.
  It renders the same interactive menu, resolves the per-task uv environments
  (provisioning them on demand, as `_resolve_py.bat` did), and launches each
  task with the right interpreter. Also exposes direct subcommands
  (`vision train <commessa>`, `vision test`, `vision new`, `vision export-onnx`,
  `vision export-openvino`, `vision dvc-save`, `vision preprocessing`,
  `vision labeling`). `model_selector.choose_model()` returns the selected model
  in-process, removing the old "Python prints `set` commands captured by a BAT
  `FOR /F` via a temp file" handshake. New `tests/test_cli.py` covers the
  environment-mapping logic that was previously untestable batch script.

### Removed
- **`onnx_converter` env**: deleted (it existed only to run `tf2onnx` for the
  TensorFlow classifier, which now exports ONNX natively via `torch.onnx`).
- **Obsolete BAT launchers**: `run_training.bat`, `run_testing.bat`,
  `run_exporting.bat`, `run_openvino_export.bat`, `run_labeling.bat` and
  `tools/preprocessing-tool.bat` — their logic now lives in the Python CLI.
  `vision.bat` is a thin shell that runs `uv run --project engine python
  scripts/cli.py %*`; `_resolve_py.bat` and `run_pytest.bat` are kept.
- **De-vendored YOLOv5**: deleted the vendored YOLOv5 source tree under
  `scripts/object_detection/` (`models/`, `utils/`, `segment/`, `classify/`,
  `data/`, `export.py`, `val.py`, `hubconf.py`, `benchmarks.py`,
  `requirements.txt` — 55 files, ~18k LOC). The task now uses the
  **Ultralytics** package directly.
- **De-vendored Anomalib**: deleted the full vendored copy of the Anomalib
  library (`scripts/anomaly_detection/anomalib/`, plus the vendored `tests/`
  and `tools/` — 310 files, ~26k LOC) that shadowed the PyPI package on
  `sys.path`. The `anomaly_detection` env now consumes Anomalib as a pinned
  dependency (`anomalib==0.7.0`, the last release exposing the legacy
  `get_configurable_parameters` / `get_model` / `get_datamodule` API used by
  the `train.py` / `test.py` wrappers). The wrappers are unchanged.

### Changed
- **Object detection on Ultralytics**: rewrote `object_detection/train.py` and
  `object_detection/test.py` as thin wrappers around the Ultralytics `YOLO`
  API (~150 LOC each, replacing the customised vendored YOLOv5 entrypoints).
  The model generation is now selected per project in `config.yaml` via a
  single `model:` field (`yolov5su` / `yolov8s` / `yolo11s` / ... and `-seg`
  variants for instance segmentation) instead of being tied to the vendored
  YOLOv5 weights. Project plumbing is preserved: config-driven dataset
  resolution, shared `data_splitter` auto-split, artifact layout under
  `artifacts/<commessa>/<modello>/`, and ONNX export with embedded performance
  metadata (mAP50 / mAP50-95 / precision / recall). The `object_detection` env
  drops the vendored stack for a minimal `ultralytics==8.3.166` + ONNX-export
  deps (`onnx>=1.12,<1.18` to avoid Ultralytics' runtime AutoUpdate), scoped to
  `sys_platform == 'win32'`. `config.yaml` template `weights:` → `model:`.
  YOLO segmentation (`yolov5_segmentation_*`) now reuses these unified wrappers.
- **Anomaly env pins** (`envs/anomaly_detection/pyproject.toml`): hard pins
  required by Anomalib 0.7.0 — `numpy==1.26.4` (its imgaug dep uses the
  NumPy-2-removed `np.sctypes`), `setuptools<81` (pytorch-lightning 1.9.x
  imports the setuptools-81-removed `pkg_resources`), plus `scikit-learn` and
  `requests` (imported by Anomalib models but not declared upstream).
- **Renamed colliding script dirs** to stop them shadowing real PyPI packages
  when `scripts/` is on `PYTHONPATH`: `scripts/onnx/` → `scripts/onnx_export/`
  and `scripts/openvino/` → `scripts/openvino_export/`. (`find_spec("openvino")`
  was resolving to the local `scripts/openvino/` namespace dir, making Anomalib
  attempt `from openvino.runtime import ...` and crash.) BAT launchers and
  `test_openvino_flow.py` updated accordingly.
- **Package manager**: migrated from Conda + pip to [uv](https://docs.astral.sh/uv/).
  Each task is now an independent uv project under `envs/<task>/`
  (`pyproject.toml` + pinned `.python-version`); the `envs/*.yml` Conda files
  were removed. A new `_resolve_py.bat` helper provisions environments on
  demand (`uv sync`) and the BAT launchers run the per-task `.venv` interpreters
  instead of `conda activate`. CI now uses `astral-sh/setup-uv`. Added an
  `onnx_converter` env (for `tf2onnx`); `classification/train.py` resolves it
  via its uv `.venv` instead of `CONDA_PREFIX`.
- **Monorepo**: the former `logos-engine` and `arche-data` repositories were
  unified into a single repo (`vision-cli`) with `engine/` and `data/` as
  top-level directories. Full git history of both was preserved.
- **Rebrand** `logos` → `vision-cli`: launcher `logos.bat` → `vision.bat`,
  ASCII banner `LOGOS` → `VISION`, env var `LOGOS_DATA_ROOT` → `VISION_DATA_ROOT`,
  package `logos-engine` → `vision-cli-engine`, console script `logos-paths`
  → `vision-paths`.
- `ARTIFACT.bat` was renamed to `logos.bat` (now `vision.bat`); ASCII banner
  updated accordingly.

### Added
- `pyproject.toml` — engine orchestration project (managed by uv); includes `ruff` and `mypy` configuration.
- `model_selector.py` — canonical file replacing the misnamed `parse_yaml.py`; `parse_yaml.py` kept as a backward-compatible shim.
- `CONFIG_KEYS` dict in `config_paths.py` separating semantic YAML key constants from filesystem paths.
- `CONTRIBUTING.md` and `CHANGELOG.md`.
- `.pre-commit-config.yaml` with `ruff`, `ruff-format`, and `mypy` hooks.
- `InterpolationMode.NEAREST` for binary mask resizing in `segmentation/src/data/dataset.py` (fixes silent IoU degradation).
- Dedicated helper functions `_normalize_config_paths` and `_copy_onnx_artifacts` extracted from `anomaly_detection/train.py`.
- `main(args)` entry-point in `classification/train.py`; script no longer executes on import.
- Module-level `logging.getLogger(__name__)` in `anomaly_detection/train.py`, `anomaly_detection/test.py`, and `dvc_manager.py`.
- Type hints on all public function signatures across core scripts.
- Google-style docstrings on all public APIs.
- GitHub Actions CI updated to `actions/checkout@v4` and `conda-incubator/setup-miniconda@v3`.

### Fixed
- **Bug**: `artifacts_root` and `dataset_root` were defined inside a `try` block in `anomaly_detection/train.py`, causing `UnboundLocalError` if path normalisation raised an exception.
- **Bug**: `segmentation/src/utils/utils.py` imported from a non-existent package `src.segmentation.models.unet` (correct path: `src.models.unet`).
- **Bug**: `ImageClassificationModel.__init__` silently ignored the `drop_rate` argument; public API now matches implementation.
- **Bug**: `classification/train.py` executed training logic at module import time (missing `if __name__ == "__main__"` guard).
- **Bug**: Mask resizing in `SegmentationDataset` used bilinear interpolation on binary labels, introducing non-integer pixel values.
- **Bug**: `configure_optimizers` in `SegmentationModels` contained an unreachable `return` statement.
- `update_model_config.py` referenced wrong script name (`configure_paths.py`) and wrong PATHS key (`data_root`) in error messages.
- `test_dvc_manager_unit.py` resolved `SCRIPTS_PATH` three levels above the test file instead of two, pointing outside the repository.
- `run_pytest.bat` moved three directory levels up from `scripts/bat/`, assuming a monorepo layout; now moves two levels to the repository root.
- `test_artifact_flow.py` wrote `.success` receipt files to `AI_ENGINE_ROOT.parent` (outside the repo); now uses pytest's `tmp_path_factory`.
- `dvc_manager.py` imported `msvcrt` (Windows-only, unused after refactor).
- `parse_yaml.py` imported `json` and `tempfile` which were never used.
- `classification/utils/utils.py` re-imported `matplotlib` and `numpy` inside function bodies (already imported at module level).

### Changed
- Image normalisation in `SegmentationDataset` reordered to `ToTensor → Resize → Normalize` (previously Normalize preceded Resize).
- `dvc_manager.py` `run_command` fixed apostrophe in "l'operazione" success message.
- `perform_classification_auto_split` now accepts explicit parameters instead of closing over module-level `args`; double shuffle removed (single seeded shuffle).
- `anomaly_detection/test.py` seed check changed from truthiness (`if seed:`) to `if seed is not None:` to correctly handle `seed=0`.

---

## [0.0.1] — Initial working version

- Functional ML pipeline covering classification, object detection, segmentation, and anomaly detection.
- DVC integration for dataset versioning.
- `logos.bat` entry point with Conda environment management (previously `ARTIFACT.bat`).
- Centralised path registry (`config_paths.py`).
