# AGENTS.md — working guide for AI coding agents

This file is the **handoff document**: what an agent needs in order to be productive in
this repository without re-deriving it from scratch. It deliberately does **not** repeat
the other docs — it points to them, then covers what they don't: the invariants, the
verification recipes, and the traps that already cost real debugging time.

| If you need… | Read |
|---|---|
| What the platform does, quickstart, commands | [`README.md`](README.md) |
| *Why* it is built this way (design decisions) | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Engine internals, config format, dev setup | [`engine/README.md`](engine/README.md) |
| Branching, commit style, PR checklist | [`engine/CONTRIBUTING.md`](engine/CONTRIBUTING.md) |
| What changed and **why** (very detailed) | [`engine/CHANGELOG.md`](engine/CHANGELOG.md) |

---

## 0. Working agreements

Non-negotiable rules for anyone — human or agent — touching this repo:

1. **Never stage, commit or modify `data/data/`.** Those are the maintainer's
   DVC-tracked datasets and pointer files; they are almost always dirty in the working
   tree. Stage explicit paths (`git add engine/... README.md`), never `git add -A` from
   the repository root.
2. **No AI attribution in commits.** No `Co-Authored-By`, no "generated with" trailers.
3. **Install packages only inside a uv environment**, never globally:
   `uv add <pkg> --project engine/envs/<env>`. Never `pip install`.
4. **Commit per logical step**, with a motivated message (see CONTRIBUTING). Don't push
   unless asked.
5. **Verify before asserting.** The single most important rule here — see §7. A claim
   like "it works" must be backed by a command that was actually run.
6. All code, comments, documentation and user-facing strings are in **English**.

> An `AGENTS.local.md` may sit next to this file (gitignored): local maintainer
> preferences and workstation-specific quirks — environment limitations that can make a
> flow unrunnable on a given machine. Read it too when it exists.

---

## 1. The 60-second mental model

One monorepo, **two lifecycles**:

```
vision-cli/
├── engine/          ← code. Versioned by git.
│   ├── scripts/     ← the CLI + one package per task backend
│   ├── envs/<task>/ ← one uv project (pyproject + uv.lock + .venv) per task
│   └── tests/
├── data/            ← data. Versioned by DVC.
│   ├── datasets/    ← projects: <commessa>/<modello>/{config.yaml, dataset/}
│   ├── artifacts/   ← outputs:  <commessa>/<modello>/{models, onnx_models, metrics, output}
│   ├── templates/   ← per-task config.yaml templates used by `new`
│   └── pretrained/  ← shared download cache for pretrained weights
└── vision.bat       ← entry point → engine/scripts/bat/vision.bat → scripts/cli.py
```

The orchestrator (`scripts/cli.py`, Python **3.9**) never imports ML libraries. It
resolves the right uv environment for a task and launches that task's **script as a
subprocess** inside it. This is what lets mutually incompatible dependency trees
(Anomalib/Lightning 1.9 vs Ultralytics vs RF-DETR vs CUDA-12.8 torch) coexist.

Domain vocabulary: a project is addressed as **`<commessa> <modello>`** (the platform's
industrial job-order origin). Those names are kept as *identifiers* in code, paths and
CLI positionals; user-facing text says "project" / "model".

---

## 2. Sources of truth — where to change what

Three registries drive almost everything. Change them, not the call sites.

| To… | Edit | Notes |
|---|---|---|
| Add/modify a task backend | `scripts/backends.py` → `REGISTRY` | Declares the env plus the train/test/evaluate/export/predictor scripts and per-backend flags. Adding a backend should touch **zero** dispatch logic. |
| Add/modify a CLI command | `scripts/cli.py` → `COMMANDS` | One `Command(...)` entry generates the subparser, the dispatch **and** the interactive menu entry. Menu keys must stay contiguous from 1. |
| Change a path | `scripts/config_paths.py` → `PATHS` | Single resolver. `VISION_DATA_ROOT` (env var, or `engine/.env`) relocates the whole data root — **use it for testing**, see §6. |
| Change config validation | `scripts/config_schemas.py` | pydantic model per task; unknown keys become explicit errors with a "did you mean" hint. Validation runs **before** the heavy env is launched. |

---

## 3. Task matrix

| `type` (in ml_pipeline.yaml) | uv env | Python | Notes |
|---|---|---|---|
| `classification` | `classification` | 3.11 | PyTorch/torchvision MobileNetV2; custom train loop + `BestCheckpoint`. |
| `object_detection` | `object_detection` | 3.11 | Ultralytics YOLO (v5/v8/v9/v10/v11). |
| `yolo_segmentation` | `object_detection` | 3.11 | Same scripts/env as YOLO; a `-seg` model in config (v8/v11 only). |
| `object_detection_rfdetr` | `object_detection_rfdetr` | 3.11 | RF-DETR (Roboflow), transformer detector. |
| `rfdetr_segmentation` | `object_detection_rfdetr` | 3.11 | Same scripts/env; `rfdetr_seg_*` variants. **The exported ONNX/IR carry no masks** — inference and the UI use the `.pth`. |
| `segmentation` | `segmentation` | 3.11 | PyTorch/SMP (U-Net/FPN) + Lightning; semantic raster masks. |
| `anomaly_detection` | `anomaly_detection` | 3.9 | Anomalib 0.7 (PaDiM by default). **CPU only** (pinned legacy torch/Lightning). `needs_test_folder=False`. |

Support environments: `openvino_env` / `openvino_quant` (3.10 — export and INT8),
`tests` (3.9), `labelimg`, `mask_painter`, `preprocessing` (3.9), plus `engine` (3.9).

---

## 4. Config contract

* `data/datasets/<commessa>/ml_pipeline.yaml` — registry of the models in a project
  (`model`, `type`, `framework`, `config_file`). The `model` field **must** match the
  model folder name: every path is built from it.
* `data/datasets/<commessa>/<modello>/config.yaml` — the per-task training config, created
  from `data/templates/<type>/config.yaml`.
* Shared knob: **`patience`** (early stopping) works for every trainable task —
  top-level for classification / YOLO / RF-DETR, `training.patience` for segmentation.
  Omitted or `0` means "run all epochs". Anomaly detection is excluded on purpose
  (PaDiM is a single-epoch feature extraction — nothing to stop early).

Templates and schemas are pinned together by a test: if a template gains a key the
schema doesn't know (or vice versa), `test_template_validates` fails.

---

## 5. Commands that actually work

```bash
# Test suite (136 tests) — runs in its own env
cd engine && uv run --project envs/tests python -m pytest -q

# Lint (the CI uses this exact pin)
uvx ruff@0.4.4 check engine/scripts engine/tests

# Run any task script inside its own env
cd engine && uv run --project envs/<env> python scripts/<backend>/<script>.py --help

# Drive the CLI non-interactively (the scriptable path)
uv run --project engine python engine/scripts/cli.py train <commessa> <modello>
uv run --project engine python engine/scripts/cli.py test  <commessa> <modello>
```

Environments are provisioned **on demand**: `cli_utils.resolve_python()` runs `uv sync`
the first time an env is used, so a missing `.venv` is never an error — deleting one is
a safe way to reset it (the lockfile makes it reproducible).

---

## 6. End-to-end validation (the safety net)

`engine/tests/e2e/make_project.py` builds a tiny synthetic project for **any** task type,
going through the real `create_project` scaffold, then patches the config for a fast CPU
run. The CI job `e2e-smoke` runs a matrix over all seven task types
(`check-dataset` → `train` → `test` → assert artifacts) with `fail-fast: false`.

CI runs lint, pytest and the smoke matrix on pushes to `develop`. An additional
Atto job verifies compact CPU ONNX export and inference under an 8 MB budget.

To reproduce locally **without touching real data**, relocate the data root and copy the
templates in (they are resolved from that root):

```bash
SCRATCH=/tmp/e2e && mkdir -p "$SCRATCH" && cp -r data/templates "$SCRATCH/templates"
cd engine
VISION_DATA_ROOT="$SCRATCH" uv run --project envs/tests python tests/e2e/make_project.py segmentation e2e seg1
VISION_DATA_ROOT="$SCRATCH" uv run --project .          python scripts/cli.py train e2e seg1
```

---

## 7. How to verify a change

The test suite is necessary but **not sufficient**: it covers pure logic and mocks. Every
bug that ever reached a user here was an *integration* bug. Match the check to the
change:

| Change | Minimum verification |
|---|---|
| Pure logic / helpers | `pytest` + `ruff` |
| Anything a task script imports | Import-smoke in the **real env**: `uv run --project envs/<env> python scripts/<...>.py --help` |
| A dependency added or removed | Import-smoke **plus** exercising the code path — a lazy import inside a function is invisible to a module import |
| A CLI flow | Run it end to end against a scratch data root (§6) |
| A user-facing string | `grep` the tests first: several assert on exact message text |

---

## 8. Traps — do not re-learn these

Every entry below is a bug that actually shipped here.

1. **Third-party libraries import things they don't declare.** Anomalib 0.7 needs
   `openvino`, and the anomaly predictor needs `onnxruntime`; neither was declared —
   the same class as the `scikit-learn` / `requests` gaps patched earlier.
2. **A lazy import (inside a function) survives an import-smoke test.** That is exactly
   how the missing `onnxruntime` slipped through. Execute the path.
3. **PyTorch ≥ 2.6 flipped `torch.load(weights_only=)` to `True`.** Anomalib 0.7 calls a
   bare `torch.load` → `UnpicklingError`. Allowlisting globals is *not* viable (the
   OmegaConf metadata embeds `typing.Any`, which `add_safe_globals` rejects); see
   `scripts/anomaly_detection/torch_compat.py`.
4. **Anomalib reads a different config key per dataset format**: `dataset.root` for
   `folder`, `dataset.path` for mvtec/btech. Set **both**.
5. **`new` scaffolds an empty `test_folder`.** Treat "missing" as *missing or empty*,
   otherwise the auto-fill never triggers and inference dies with "no images found".
6. **Isolated runs persist split membership only**: `split.json` stores paths
   relative to the project dataset. `split_storage.input_scope()` rebuilds
   temporary links for training, evaluation, and export calibration.
7. **Ultralytics refuses a directory whose images sit one level down.** When seeding a
   test folder from a paired split, copy `<split>/images`, not the split root.
8. **Never prompt in a documented non-interactive path.** A scripted run has no stdin:
   `input()` raises `EOFError` and kills the run. Default sensibly instead.
9. **`Path("")` equals `Path(".")`** — an empty path argument silently scans the current
   working directory (this once made INT8 calibration "find" 3334 unrelated images).
10. **`Path.absolute()` does not normalise `..`**, and anomalib discards any path whose
    parts start with `.` — so a `..` in the path yields zero images. Use `resolve()`.
11. **Don't name a directory under `scripts/` after a real package** (`openvino_export/`,
    not `openvino/`): `scripts/` is on `PYTHONPATH`, and a leftover folder — even one
    containing only `__pycache__` — becomes a namespace package that masks the real
    import.
12. **`config_schemas.py` must keep `typing.Optional/Dict/List`.** pydantic evaluates
    annotations at runtime and this env is Python 3.9; the pyupgrade rewrites would break
    it (hence the ruff per-file ignore).
13. **Tests assert on user-facing strings.** Changing a message breaks tests in
    `test_cli.py`, `test_config_schemas.py`, `test_dataset_check.py`,
    `test_dvc_manager_unit.py` and `test_artifact_flow.py`. Update both sides.
14. **Anything reaching a DataLoader worker must be picklable.** Ultralytics pickles
    the dataset — transforms included — to its workers (spawn on Windows). A class
    created *inside a function* cannot be pickled: patch a method on the real class
    instead of building a local subclass (see
    `object_detection/albumentations_patch.py`). This only shows up in a real
    training run, never in a unit test.
15. **A config section nobody reads is worse than a missing one.** The
    `albumentations:` block sat in the YOLO template for a long time being silently
    ignored. When adding a config key, wire it *and* validate it in
    `config_schemas.py`; when a library only warns about bad input (albumentations
    drops unknown kwargs with a `UserWarning`), promote that warning to an error.

---

## 9. Known blind spots

An honest list of what is **not** verified, so nobody claims otherwise:

* **RF-DETR training and `compare`** are exercised only by CI: an OS code-integrity
  policy can block the unsigned native wheel they depend on (`faster_coco_eval`), which
  makes them unrunnable on some Windows machines. RF-DETR *inference* is unaffected.
* **The full export → OpenVINO → INT8 chain** has unit coverage and guards, but no
  recent end-to-end run on a real model.
* **RF-DETR segmentation has no mask export** (ONNX/IR are detection-only); inference
  and the UI fall back to the `.pth` checkpoint.
* The **labeling / preprocessing / mask-painter** GUI tools are launched but not
  automatically tested.
* The README **Results** table is intentionally empty: `compare` is a per-dataset
  decision tool, not a fixed benchmark.
