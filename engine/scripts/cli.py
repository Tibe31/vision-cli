"""Vision CLI — unified Python launcher.

Replaces the former Windows-only ``scripts/bat/*.bat`` orchestration with a
single, testable Python entry point. It renders the interactive menu, resolves
paths and the per-task uv environments, and launches each task with the right
interpreter (see ``cli_utils``).

Run the interactive menu::

    python cli.py

Or invoke a command directly. With ``modello`` on the command line the run is
**non-interactive**: the model entry is resolved by name and no prompt is
shown (missing flags fall back to defaults) — scriptable and CI-friendly::

    python cli.py train <commessa> [modello]
    python cli.py test  <commessa> [modello] [--conf-thres X] [--model-path P]
                                   [--input-size H W] [--mode pytorch|onnx] [--run B]
    python cli.py evaluate <commessa> [modello] [--model-path P] [--split val] [--run B]
    python cli.py compare  <commessa> [modello] --backends yolo11n,rfdetr_nano [--epochs N]
    python cli.py demo  --task detection|segmentation --backend yolo|rfdetr
                        --variant V --images DIR [--conf X]
    python cli.py new   <commessa> <modello> <model_type>
    python cli.py remove-model <commessa> [modello] [--keep-data] [--yes]
    python cli.py export-onnx <commessa>
    python cli.py export-openvino <commessa>
    python cli.py export-dataset <commessa>
    python cli.py convert-masks <commessa> [modello] [--class-values 1,2,3]
                                [--to-project <new> --type yolo_segmentation]
    python cli.py dvc-save
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import yaml

# Ensure the shared scripts/ directory is importable.
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import backends
import cli_utils
import compare_utils
import create_project
import dataset_check
import model_selector
from config_paths import PATHS
from object_detection_rfdetr.variants import (
    COMPACT_ONNX_SUFFIX,
    DETECTION_VARIANTS,
    SEGMENTATION_VARIANTS,
)
from split_storage import input_scope, run_split_dir

SCRIPTS = Path(PATHS["scripts"])
DATA = Path(PATHS["data"])
ARTIFACTS = Path(PATHS["artifacts"])
TEMPLATES = Path(PATHS["templates"])

ALGO_CHOICES = {
    "1": "classification",
    "2": "object_detection",
    "3": "segmentation",        # may be remapped to yolo_segmentation
    "4": "anomaly_detection",
}

# ANSI colours
BLUE, RED, YELLOW, RESET = "\033[94m", "\033[91m", "\033[93m", "\033[0m"

# `compare` trains every backend for the SAME number of epochs (fairness); when
# the user doesn't pass --epochs this shared default is used instead of each
# template's own default (which differ, e.g. YOLO 2 vs RF-DETR 50).
DEFAULT_COMPARE_EPOCHS = 50


def _pause() -> None:
    try:
        input("\nPress Enter to return to the main menu...")
    except EOFError:
        pass


def _print_banner() -> None:
    try:
        import pyfiglet
        print(BLUE + pyfiglet.figlet_format("VISION").rstrip() + RESET)
    except Exception:  # noqa: BLE001 — banner is cosmetic
        print(BLUE + "VISION" + RESET)
    print(RED + "        Vision CLI - Computer Vision Platform" + RESET)


# ---------------------------------------------------------------------------
# Interactive helpers
# ---------------------------------------------------------------------------

def _list_commesse() -> list:
    if not DATA.is_dir():
        return []
    return sorted([d.name for d in DATA.iterdir() if d.is_dir()])


def _select_commessa() -> str | None:
    """Prompt for a commessa, accepting either a list index or a raw name."""
    commesse = _list_commesse()
    print("\n" + "=" * 47)
    print(" Available projects — pick one:")
    print("=" * 47)
    if commesse:
        for i, c in enumerate(commesse, 1):
            print(f"  [{i}] {c}")
    else:
        print("  [WARN] No project found.")
    print("=" * 47)

    raw = input("Enter the number (index) or the project name: ").strip()
    if not raw:
        return None
    if raw.isdigit() and 1 <= int(raw) <= len(commesse):
        return commesse[int(raw) - 1]
    return raw


def _config_file_folder(config_file) -> str | None:
    """Return the model-folder component of a ml_pipeline ``config_file`` entry.

    ``config_file`` looks like ``<commessa>/<modello>/config.yaml``; this returns
    the ``<modello>`` part, or None if it can't be determined.
    """
    if not config_file:
        return None
    parts = Path(str(config_file)).parts
    return parts[1] if len(parts) >= 2 else None


def _model_type_for(commessa: str, modello: str) -> str | None:
    """Look up a model's ``type`` from the commessa's ml_pipeline.yaml."""
    ml_path = DATA / commessa / "ml_pipeline.yaml"
    if not ml_path.exists():
        return None
    try:
        with open(ml_path) as f:
            data = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return None
    for entry in data.get("models", []):
        if entry.get("model") == modello:
            return entry.get("type")
    return None


def _validate_config_schema(cfg_path: Path, model_type: str) -> bool:
    """Validate config.yaml against the task's schema; print errors if any.

    Runs in the orchestration env *before* provisioning/launching the heavy
    task environment, so a typo'd config fails in a second with a pointed
    message instead of being silently ignored mid-training. Degrades
    gracefully (skip + warning) if pydantic is unavailable.
    """
    try:
        from config_schemas import validate_config
    except ImportError:
        print("[WARN] pydantic not available: skipping config validation "
              "(run 'uv sync --project engine').")
        return True

    try:
        with open(cfg_path, encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    except yaml.YAMLError as exc:
        print(f"\n[ERROR] config.yaml is not valid YAML: {exc}")
        return False

    errors = validate_config(model_type, config)
    if not errors:
        return True

    print(f"\n[ERROR] invalid config.yaml for type '{model_type}' ({cfg_path}):")
    for err in errors:
        print(f"  - {err}")
    print("  Fix the file and retry.")
    return False


def _check_model_config(commessa: str, model: dict) -> bool:
    """Verify the selected model's config.yaml exists and is valid.

    Paths are built from the ``model`` field (the folder name), so a common
    mistake is renaming the folder without updating ``model`` in ml_pipeline.yaml
    (or vice-versa). When the file exists, its content is validated against the
    task's schema (see ``config_schemas``). Returns True only if both checks
    pass; otherwise prints an actionable message and returns False.
    """
    modello = model.get("model")
    cfg = DATA / commessa / modello / "config.yaml"
    if cfg.exists():
        return _validate_config_schema(cfg, model.get("type"))

    print(f"\n[ERROR] config.yaml not found for model '{modello}'.")
    print(f"  Expected at: {cfg}")

    folder = _config_file_folder(model.get("config_file"))
    if folder and folder != modello:
        print(f"  WARN: in ml_pipeline.yaml the 'model' field is '{modello}', but 'config_file'")
        print(f"  points to folder '{folder}'. The 'model' field MUST match the model folder")
        print("  name (the pipeline paths are built from 'model').")
        print(f"  -> set 'model: {folder}' or rename the folder to '{modello}'.")

    commessa_dir = DATA / commessa
    if commessa_dir.is_dir():
        folders = sorted(d.name for d in commessa_dir.iterdir() if d.is_dir())
        if folders:
            print(f"  Model folders under {DATA / commessa}: {', '.join(folders)}")
    return False


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_new(commessa: str, modello: str, model_type: str) -> None:
    """Scaffold a new project and register it with DVC."""
    num_classes = class_names = None
    if model_type == "classification":
        num_classes, class_names = create_project.handle_new_classification_project(model_type)

    print("\nCreating the project structure...")
    logs = create_project.scaffold_project(
        commessa, modello, model_type, num_classes=num_classes, class_names=class_names
    )
    for line in logs:
        print(line)

    # Register the new project with DVC (cwd = data root, as the BAT did).
    print("\nRegistering the new project with DVC...")
    data_root = Path(PATHS["ai_data_root"])
    cli_utils.run_in_env(
        "engine", SCRIPTS / "dvc_add_safe.py", [os.path.relpath(DATA / commessa, data_root)], cwd=data_root
    )
    print(f"Project {commessa} registered with DVC.")

    dataset_dir = DATA / commessa / modello / "dataset"
    print(f"\nPut the training images in:\n  {dataset_dir}")
    if model_type in ("object_detection", "object_detection_rfdetr", "yolo_segmentation", "rfdetr_segmentation"):
        seg_types = ("yolo_segmentation", "rfdetr_segmentation")
        fmt = "YOLO-seg polygon" if model_type in seg_types else "YOLO box"
        print(f"  -> ALL images in 'images', {fmt} labels (.txt) in 'labels'.")
    elif model_type == "segmentation":
        print("  -> ALL images in 'images', binary masks in 'masks' (same filename).")
    elif model_type == "anomaly_detection":
        print("  -> NORMAL images in 'train', defects in 'abnormal', normals in 'test'.")
    if model_type != "anomaly_detection":
        print("  NOTE: no manual train/val/test folders — the split runs automatically")
        print("  at training time (auto_split in config.yaml, ratios configurable). For a")
        print("  manual split: disable auto_split and create dataset/train and dataset/val.")
    try:
        os.startfile(str(dataset_dir))  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass


def _dir_size_mb(path: Path) -> float:
    """Total size (MB) of a directory tree, 0 if missing."""
    if not path.is_dir():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / (1024 * 1024)


def cmd_remove_model(commessa: str | None = None, modello: str | None = None,
                     keep_data: bool = False, assume_yes: bool = False) -> None:
    """Remove a model from a project: its ml_pipeline.yaml entry and (by default)
    its dataset folder and artifacts.

    Destructive — deletes trained checkpoints and, unless ``--keep-data``, the
    dataset. Shows exactly what will be removed and asks for confirmation
    (``--yes`` to skip it in scripts). Handles the case where the folders were
    already deleted by hand: it still cleans the ml_pipeline.yaml entry.
    """
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("No project selected.")
        return
    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")
    model_type = model.get("type", "?")

    data_dir = DATA / commessa / modello
    artifacts_dir = ARTIFACTS / commessa / modello
    ml_path = DATA / commessa / "ml_pipeline.yaml"

    print(f"\n--- REMOVE MODEL ---\n Project: {commessa}\n Model: {modello} "
          f"(type: {model_type})\n")
    print("The following will be removed:")
    print(f"  - the entry in {ml_path.name}")
    if not keep_data:
        if data_dir.is_dir():
            print(f"  - data:      {data_dir}  ({_dir_size_mb(data_dir):.1f} MB)")
        if artifacts_dir.is_dir():
            print(f"  - artifacts: {artifacts_dir}  ({_dir_size_mb(artifacts_dir):.1f} MB)")
        if not data_dir.is_dir() and not artifacts_dir.is_dir():
            print("  - (no data/artifacts folder found: cleaning only the registry)")
    else:
        print("  (--keep-data: data and artifacts folders kept)")

    if not assume_yes:
        try:
            if input("\nConfirm removal? (y/n): ").strip().lower() != "y":
                print("Operation cancelled.")
                return
        except (KeyboardInterrupt, EOFError):
            print("\nOperation cancelled.")
            return

    removed, remaining = create_project.remove_model_entry(commessa, modello)
    print(f"[OK] ml_pipeline entry removed ({removed}); remaining models: {remaining}.")

    if not keep_data:
        for target in (data_dir, artifacts_dir):
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
                print(f"[OK] Removed folder: {target}")
        print("\nNOTE: data is versioned with DVC. Run 'Save Data Changes (DVC)' "
              "(menu 8) to record the removal.")
    if remaining == 0:
        print(f"\nNo model left in project '{commessa}' "
              f"(the project folder and ml_pipeline.yaml were kept).")


def cmd_train(commessa: str | None = None, modello: str | None = None,
              evaluate_after: bool = True) -> None:
    """Train a model for the selected commessa/modello.

    With ``modello`` (``vision train <commessa> <modello>``) the model entry is
    resolved by name from ml_pipeline.yaml without prompting — the
    non-interactive path. Otherwise the interactive picker is shown.

    After a successful training the quantitative evaluation runs automatically
    on the validation split (``evaluate_after=False`` / ``--no-evaluate`` to
    skip; task types without an evaluate flow are skipped silently).
    """
    non_interactive = modello is not None
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("No project selected.")
        return

    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")
    model_type = model.get("type")
    backend = backends.get_backend(model_type)
    env = backends.env_for(model_type, model.get("env"))

    script = backend.train_path if backend else None
    print(f"\n--- SUMMARY ---\n Project: {commessa}\n Model: {modello}\n"
          f" Type: {model_type}\n Env: {env}\n Script: {script}\n")
    if script is None or not script.exists():
        print(f"ERROR: training script not found for '{model_type}'.")
        return
    if not _check_model_config(commessa, model):
        return

    run_dir = (ARTIFACTS / commessa / modello / "runs" / f"train_{uuid4().hex[:12]}").resolve()
    run_dir.mkdir(parents=True)
    config_path = DATA / commessa / modello / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    detection_types = {"object_detection", "object_detection_rfdetr", "yolo_segmentation", "rfdetr_segmentation"}
    if model_type in detection_types and not config.get("run_name"):
        config["run_name"] = run_dir.name
    if model_type == "anomaly_detection":
        config.setdefault("visualization", {})["show_images"] = False
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"Run: {run_dir.name}\nArtifacts: {run_dir}")

    rc = cli_utils.run_in_env(env, script, [commessa, modello], run_dir=run_dir)
    if rc:
        print(f"[ERROR] Training exited with code {rc}.")
        if non_interactive:
            raise SystemExit(rc)
        return

    eval_script = backend.evaluate_path
    if evaluate_after and eval_script is not None and eval_script.exists():
        print("\n--- Automatic evaluation on the validation split ---")
        cli_utils.run_in_env(env, eval_script, [commessa, modello], run_dir=run_dir)


def _val_split_dir(commessa: str, modello: str) -> Path:
    """Locate the validation split produced by the last auto-split.

    The splitters don't agree on where they write: the object-detection and
    classification ones use ``<project>/tmp_split``, while the segmentation one
    writes under ``<project>/dataset/tmp_split``. Return the first that exists
    (falling back to the first candidate, so callers can report it).
    """
    project = DATA / commessa / modello
    candidates = [project / "tmp_split" / "val", project / "dataset" / "tmp_split" / "val"]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def _test_images_source(val_split: Path) -> Path:
    """Return the directory to use for inference on a validation split.

    Paired layouts (detection / segmentation) keep the images in
    ``<split>/images`` next to ``labels``/``masks``; the inference scripts want a
    folder **of images** (Ultralytics rejects a directory whose images sit one
    level down), so that sub-folder is the source. Class-folder layouts
    (classification) are used as-is — there the sub-directories *are* the
    expected structure.
    """
    images = val_split / "images"
    return images if images.is_dir() else val_split


@input_scope()
def cmd_test(commessa: str | None = None, modello: str | None = None,
             conf_thres: float | None = None, model_file: str | None = None,
             input_size: list | None = None, mode: str | None = None,
             run: str | None = None, use_onnx: bool = False,
             use_openvino: bool = False, onnx_precision: str | None = None,
             images: str | None = None, device: str | None = None) -> None:
    """Run inference/testing for the selected commessa/modello.

    Passing ``modello`` (``vision test <commessa> <modello> [flags]``) selects
    the non-interactive path: the model entry is resolved by name and **no
    prompt is shown** — missing parameters fall back to their defaults. In the
    interactive path (menu / no modello) the behaviour is unchanged.

    Args:
        conf_thres: Confidence/threshold value (forwarded with the backend's
            flag, ``--conf-thres`` or ``--threshold``).
        model_file: Explicit checkpoint/model path, skips the task script's
            interactive selection (forwarded as ``--model-path``).
        input_size: ``[H, W]`` inference size override for supported checkpoints.
        mode: ``pytorch``/``onnx`` inference engine (segmentation only).
        device: ``auto``, ``cpu`` or ``cuda`` for supported backends.
    """
    non_interactive = modello is not None
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("No project selected.")
        return

    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")
    model_type = model.get("type")

    # Let the user pick among all trained models under the project's models/
    # (normal training and/or compare runs); the choice swaps in that run's
    # backend + checkpoint, the dataset/classes/test folder stay the project's.
    explicit_model_file = model_file is not None
    runs = _discover_models(commessa, modello, model_type)
    if explicit_model_file and not run:
        selected_path = Path(model_file).resolve()
        chosen = next((item for item in runs if item.get("run_dir") in selected_path.parents), None)
    else:
        chosen = _select_run(runs, modello, run, non_interactive)
    if run and chosen is None:
        raise SystemExit(f"No trained run matches '{run}'.")
    if onnx_precision and not runs and not explicit_model_file:
        raise SystemExit("A trained run is required to select an ONNX precision.")
    # --onnx/--openvino without --run: act on the newest model.
    if (chosen is None and not run and not explicit_model_file and runs
            and (use_onnx or use_openvino or onnx_precision or runs[0].get("run_dir"))):
        chosen = runs[0]
    env_hint = model.get("env")
    if chosen:
        model_type = chosen["model_type"]
        env_hint = None
        if not explicit_model_file:
            model_file = chosen["checkpoint"]

    # Offer/apply an inference engine (checkpoint / ONNX / OpenVINO). The chosen
    # artefact is passed as --model-path and each backend's test script picks the
    # engine from the extension (.onnx / .xml). Skipped with an explicit --model-path.
    if not explicit_model_file and chosen:
        engines = [("base", chosen["checkpoint"])]
        if chosen.get("onnx") and model_type in _ONNX_TESTABLE:
            engines.append(("onnx", chosen["onnx"]))
        if chosen.get("openvino") and model_type in _OPENVINO_TESTABLE:
            engines.append(("openvino", chosen["openvino"]))
        if model_type in _ONNX_TESTABLE:
            onnx_dir = (chosen.get("run_dir") or ARTIFACTS / commessa / modello) / "onnx_models"
            for precision in ("fp16", "int8"):
                path = onnx_dir / f"{chosen['run_name']}_{precision}.onnx"
                if path.is_file():
                    engines.append((precision, str(path)))
        picked = onnx_precision or ("openvino" if use_openvino else "onnx" if use_onnx or mode == "onnx" else None)
        if picked is None and not non_interactive and len(engines) > 1:
            labels = {"base": "base (checkpoint)", "onnx": "ONNX", "openvino": "OpenVINO",
                      "fp16": "ONNX FP16", "int8": "ONNX INT8"}
            print("\nInference engine:")
            for i, (name, _) in enumerate(engines, 1):
                print(f"  [{i}] {labels[name]}")
            raw = input(f"Which engine? [1-{len(engines)}, Enter = 1]: ").strip()
            idx = int(raw) if raw.isdigit() and 1 <= int(raw) <= len(engines) else 1
            picked = engines[idx - 1][0]
        if picked and picked != "base":
            avail = dict(engines)
            if picked in avail:
                model_file = avail[picked]
                print(f"[INFO] Engine: {picked} -> {model_file}")
            elif onnx_precision:
                raise SystemExit(f"ONNX {onnx_precision.upper()} is not available for this run.")
            else:
                print(f"[WARN] Engine '{picked}' not available for this model; "
                      "using the checkpoint.")

    backend = backends.get_backend(model_type)
    if backend is None:
        print(f"ERROR: unknown model type '{model_type}'.")
        return
    env = backends.env_for(model_type, env_hint)

    # Validate the project's config.yaml (against its own type); the run override
    # only swaps the backend + checkpoint, the dataset/classes are shared.
    if not _check_model_config(commessa, model):
        return

    run_dir = chosen.get("run_dir") if chosen else None
    test_folder = DATA / commessa / modello / "test_folder"
    legacy_folder = ARTIFACTS / commessa / modello / "test_folder"
    if not test_folder.is_dir() and legacy_folder.is_dir():
        test_folder = legacy_folder
    output_path = ARTIFACTS / commessa / modello / "output"
    model_path = ARTIFACTS / commessa / modello / "models"

    # Older auto-filled test folders have a marker. Read validation inputs
    # directly for those folders and for projects without custom test images.
    if run_dir is not None:
        output_path = run_dir / "inference" / uuid4().hex[:12]
        model_path = run_dir / "models"
    if images:
        test_folder = Path(images).resolve()
        if not test_folder.is_dir():
            raise SystemExit(f"Test image folder not found: {test_folder}")
    elif run_dir is not None and backend.needs_test_folder:
        auto_filled = (test_folder / ".auto_from_val_split").exists()
        if auto_filled or not test_folder.is_dir() or not any(test_folder.iterdir()):
            val_split = run_split_dir(DATA / commessa / modello, run_dir) / "val"
            if not val_split.is_dir():
                val_split = DATA / commessa / modello / "dataset" / "val"
            test_folder = _test_images_source(val_split)
    elif backend.needs_test_folder:
        val_split = _val_split_dir(commessa, modello)
        if not test_folder.is_dir() or not any(test_folder.iterdir()) or (test_folder / ".auto_from_val_split").exists():
            test_folder = _test_images_source(val_split)

    extra: list = []
    if conf_thres is not None:
        extra += [backend.test_conf_flag, str(conf_thres)]
    elif not non_interactive:
        conf = input("\nEnter the confidence/threshold (0-1) or press Enter for defaults: ").strip()
        if conf:
            extra += [backend.test_conf_flag, conf]
    exported_model = bool((model_file and str(model_file).lower().endswith((".onnx", ".xml")))
                          or mode == "onnx")
    if input_size is not None and (len(input_size) != 2 or any(v <= 0 for v in input_size)):
        raise SystemExit("Input size must be two positive integers: HEIGHT WIDTH.")
    if input_size and (not backend.supports_input_size or exported_model):
        raise SystemExit("Input size can only be overridden for YOLO or semantic segmentation checkpoints; "
                         "exported models use their embedded input shape.")
    if backend.supports_input_size and not exported_model:
        if input_size:
            extra += ["--input-size", *[str(v) for v in input_size]]
        elif not non_interactive:
            size = input("Inference input size 'H W' or Enter for model/config default: ").strip()
            if size:
                values = size.split()
                if len(values) != 2 or not all(v.isdigit() and int(v) > 0 for v in values):
                    raise SystemExit("Input size must be two positive integers: HEIGHT WIDTH.")
                extra += ["--input-size", *values]
    if device is None and not non_interactive and backend.supports_device:
        device = input("Device [auto/cpu/cuda] (Enter = auto): ").strip().lower() or "auto"
    if device not in (None, "auto", "cpu", "cuda"):
        raise SystemExit("Device must be auto, cpu, or cuda.")
    if device == "cuda" and not backend.supports_device:
        raise SystemExit(f"CUDA inference is not supported for '{model_type}'.")
    if device in ("cpu", "cuda") and backend.supports_device:
        extra += ["--device", device]
    if model_file:
        extra += ["--model-path", model_file]
    if mode:
        if model_type == "segmentation":
            extra += ["--mode", mode]
        else:
            print(f"[WARN] --mode is only supported by segmentation; ignored for '{model_type}'.")

    script = backend.test_path
    if not script.exists():
        print(f"ERROR: test script not found for '{model_type}'.")
        return

    print(f"Inference output: {output_path}")
    status = cli_utils.run_in_env(
        env, script, [commessa, modello, str(test_folder), str(output_path), str(model_path), *extra],
        **_run_context(chosen),
    )
    if status and non_interactive:
        raise SystemExit(status)


def cmd_evaluate(commessa: str | None = None, modello: str | None = None,
                 model_file: str | None = None, split: str | None = None,
                 run: str | None = None) -> None:
    """Quantitative evaluation of a trained model on a labelled split.

    Produces real metrics per task (mAP for detection, IoU/Dice for
    segmentation, accuracy/F1/AUC for classification), printed and saved to
    ``artifacts/<commessa>/<modello>/metrics/metrics.json``. The evaluate
    scripts are non-interactive: without ``--model-path`` the newest
    checkpoint is used.
    """
    non_interactive = modello is not None
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("No project selected.")
        return

    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")
    model_type = model.get("type")

    # Same as `test`: pick which trained model under models/ to evaluate.
    runs = _discover_models(commessa, modello, model_type)
    chosen = _select_run(runs, modello, run, non_interactive)
    if chosen is None and not run and model_file is None and runs and runs[0].get("run_dir"):
        chosen = runs[0]
    env_hint = model.get("env")
    if chosen:
        model_type = chosen["model_type"]
        env_hint = None
        if model_file is None:
            model_file = chosen["checkpoint"]

    backend = backends.get_backend(model_type)
    if backend is None:
        print(f"ERROR: unknown model type '{model_type}'.")
        return
    script = backend.evaluate_path
    if script is None:
        print(f"Type '{model_type}' has no dedicated quantitative evaluation.")
        if model_type == "anomaly_detection":
            print("Metrics (AUROC/F1) are reported by anomalib's test stage.")
        return
    if not script.exists():
        print(f"ERROR: evaluation script not found for '{model_type}'.")
        return
    if not _check_model_config(commessa, model):
        return

    env = backends.env_for(model_type, env_hint)
    extra: list = []
    if model_file:
        extra += ["--model-path", model_file]
    if split:
        extra += ["--split", split]
    cli_utils.run_in_env(env, script, [commessa, modello, *extra], **_run_context(chosen))


# Standalone COCO-pretrained playground: backend -> (uv env, demo script).
# Independent of ml_pipeline.yaml/projects — just a model + a folder of images.
DEMO_BACKENDS = {
    "yolo": ("object_detection", "object_detection/demo.py"),
    "rfdetr": ("object_detection_rfdetr", "object_detection_rfdetr/demo.py"),
}


_DEMO_VARIANT_HELP = (
    "YOLO size (e.g. yolo11n) or RF-DETR size "
    f"(detection: {', '.join(DETECTION_VARIANTS)}; "
    f"segmentation: {', '.join(SEGMENTATION_VARIANTS)})."
)


def _prompt_demo_variant(backend: str, task: str, default: str) -> str:
    if backend == "rfdetr":
        variants = SEGMENTATION_VARIANTS if task == "segmentation" else DETECTION_VARIANTS
        hint = "/".join(variants)
    else:
        hint = "yolo11n/s/m, yolov8n, ..."
    return input(f"Variant/size [{hint}] (Enter = {default}): ").strip() or default


def cmd_demo(images: str | None = None, backend: str | None = None,
             variant: str | None = None, output: str | None = None,
             conf: float | None = None, task: str | None = None,
             device: str | None = None, input_size: list | None = None) -> None:
    """Run a COCO-pretrained model on any folder of images (no project needed).

    A quick playground: pick a task (object detection or instance
    segmentation) and a backend (Ultralytics YOLO or RF-DETR), point it at a
    folder, and get annotated images with real COCO class names. Weights are
    auto-downloaded on first use.
    """
    interactive = task is None or backend is None or images is None
    if task is None:
        print("\nChoose the task:")
        print("  1. Object detection (boxes)\n  2. Instance segmentation (masks)")
        task = {"1": "detection", "2": "segmentation"}.get(input("Enter the number (1-2): ").strip())
    if task not in ("detection", "segmentation"):
        print("[ERROR] Invalid task.")
        return

    if backend is None:
        print("\nChoose the pretrained model (COCO):")
        print("  1. Ultralytics YOLO\n  2. RF-DETR (Roboflow)")
        choice = input("Enter the number (1-2): ").strip()
        backend = {"1": "yolo", "2": "rfdetr"}.get(choice)
    if backend not in DEMO_BACKENDS:
        print("[ERROR] Invalid backend.")
        return

    if not images:
        images = input("Folder with the images to analyze: ").strip().strip('"')
    if not images or not Path(images).is_dir():
        print(f"[ERROR] Invalid images folder: {images}")
        return

    if interactive and device is None:
        device = input("Device [auto/cpu/cuda] (Enter = auto): ").strip().lower() or "auto"
    if device not in (None, "auto", "cpu", "cuda"):
        raise SystemExit("Device must be auto, cpu, or cuda.")
    if input_size is not None and (len(input_size) != 2 or any(v <= 0 for v in input_size)):
        raise SystemExit("Input size must be two positive integers: HEIGHT WIDTH.")
    if backend != "yolo" and input_size:
        raise SystemExit("RF-DETR pretrained variants use their built-in input resolution.")
    if backend == "yolo" and interactive and input_size is None:
        raw_size = input("Inference input size 'H W' or Enter for model default: ").strip()
        if raw_size:
            values = raw_size.split()
            if len(values) != 2 or not all(v.isdigit() and int(v) > 0 for v in values):
                raise SystemExit("Input size must be two positive integers: HEIGHT WIDTH.")
            input_size = [int(v) for v in values]
    if not variant:
        default = "yolo11n" if backend == "yolo" else "nano"
        variant = _prompt_demo_variant(backend, task, default)

    env, script_rel = DEMO_BACKENDS[backend]
    if output is None:
        output = str(ARTIFACTS / "_demo" / f"{backend}_{task}_{variant}")

    extra: list = ["--images", images, "--output", output,
                   "--variant", variant, "--task", task]
    if conf is not None:
        extra += ["--conf", str(conf)]
    if device in ("cpu", "cuda"):
        extra += ["--device", device]
    if input_size:
        extra += ["--input-size", *[str(v) for v in input_size]]
    print(f"\n Task: {task}\n Backend: {backend}\n Variant: {variant}\n"
          f" Images: {images}\n Output: {output}\n")
    cli_utils.run_in_env(env, SCRIPTS / script_rel, extra)


def _test_exported_model_interactive(extension: str) -> None:
    label = "ONNX" if extension == ".onnx" else "OpenVINO"
    model_path = Path(input(f"{label} model file ({extension}): ").strip().strip('"')).expanduser().resolve()
    if not model_path.is_file() or model_path.suffix.lower() != extension:
        print(f"[ERROR] {label} model file not found: {model_path}")
        return
    if extension == ".xml" and not model_path.with_suffix(".bin").is_file():
        print(f"[ERROR] OpenVINO weights file not found: {model_path.with_suffix('.bin')}")
        return
    images = Path(input("Folder with images to test: ").strip().strip('"')).expanduser().resolve()
    if not images.is_dir() or not any(
        path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        for path in images.rglob("*") if path.is_file()
    ):
        print(f"[ERROR] No supported images found in: {images}")
        return
    if extension == ".onnx":
        info_script = SCRIPTS / "onnx_model_info.py"
        raw_info = cli_utils.run_capture("onnx_inspect", info_script, [str(model_path)])
        try:
            model_info = json.loads(raw_info) if raw_info else {}
        except json.JSONDecodeError:
            model_info = {}
    else:
        try:
            model_info = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            model_info = {}
    backend_type = model_info.get("backend")
    if backend_type not in {"object_detection", "object_detection_rfdetr"}:
        reason = model_info.get("error", f"{label} metadata could not be read.")
        print(f"[ERROR] Cannot identify the model backend automatically: {reason}")
        print("Re-export the model with Vision CLI to include backend metadata.")
        return
    if extension == ".xml":
        options = "auto/cpu/gpu" if backend_type == "object_detection_rfdetr" else "auto/cpu"
        device = input(f"Device [{options}] (Enter = auto): ").strip().lower() or "auto"
        if device not in options.split("/"):
            print(f"[ERROR] Device must be one of {options}.")
            return
    else:
        device = input("Device [cpu/cuda] (Enter = automatic): ").strip().lower()
    if extension == ".onnx" and device and device not in ("cpu", "cuda", "cuda:0"):
        print("[ERROR] Device must be cpu, cuda, or cuda:0.")
        return
    backend = backends.get_backend(backend_type)
    output = ARTIFACTS / "_demo" / f"{model_path.stem}_{uuid4().hex[:8]}"
    args = ["_pretrained", model_path.stem, str(images), str(output), str(model_path),
            "--model-path", str(model_path)]
    if extension == ".xml" and backend_type == "object_detection_rfdetr":
        args.extend(["--device", "cuda" if device == "gpu" else device])
    elif device and device != "auto":
        args.extend(["--device", device])
    print(f"\nModel: {model_path}\nBackend: {backend_type}\n"
          f"Variant: {model_info.get('variant') or 'unknown'}\n"
          f"Images: {images}\nOutput: {output}\n")
    cli_utils.run_in_env(backends.env_for(backend_type, None), backend.test_path, args)


def _demo_interactive() -> None:
    print("1. Try a COCO-pretrained model\n"
          "2. Test an exported ONNX model\n"
          "3. Test an exported OpenVINO model")
    choice = input("Choose an option [1/2/3] (Enter = 1): ").strip()
    if choice in ("", "1"):
        cmd_demo()
    elif choice == "2":
        _test_exported_model_interactive(".onnx")
    elif choice == "3":
        _test_exported_model_interactive(".xml")
    else:
        print("[ERROR] Choose option 1, 2, or 3.")


def _run_checkpoint(models_dir: Path) -> Path | None:
    """Find the newest trained checkpoint in the given directory tree."""
    candidates = [path for pattern in ("best.pt", "checkpoint_best_total.pth", "best_model*.ckpt")
                  for path in models_dir.rglob(pattern)]
    if not candidates:
        candidates = [path for pattern in ("*.pt", "*.pth", "*.ckpt")
                      for path in models_dir.rglob(pattern)]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _infer_model_type(project_type: str, ckpt: Path) -> str:
    """Infer a checkpoint's backend from the project family + checkpoint kind.

    Within a family that ships two backends, the checkpoint format disambiguates
    them: Ultralytics writes ``.pt``, RF-DETR writes ``.pth``. Families with a
    single backend (SMP segmentation, classification, anomaly) keep the project's
    own type. This is what lets a project's ``models/`` dir hold both a YOLO and
    an RF-DETR run (e.g. from ``compare``) and still test the right one.
    """
    is_pth = ckpt.suffix.lower() == ".pth"
    if project_type in ("object_detection", "object_detection_rfdetr"):
        return "object_detection_rfdetr" if is_pth else "object_detection"
    if project_type in ("yolo_segmentation", "rfdetr_segmentation"):
        return "rfdetr_segmentation" if is_pth else "yolo_segmentation"
    return project_type


def _find_onnx(onnx_dir: Path, name: str, *, compact: bool = True) -> str | None:
    """Locate a run's exported ONNX (naming differs across backends)."""
    candidates = [onnx_dir / f"{name}_best.onnx", onnx_dir / f"{name}.onnx"]
    if compact:
        candidates.insert(0, onnx_dir / f"{name}{COMPACT_ONNX_SUFFIX}")
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return None


def _single_standard_onnx(onnx_dir: Path) -> str | None:
    models = [path for path in onnx_dir.glob("*.onnx")
              if not path.name.endswith((COMPACT_ONNX_SUFFIX, "_fp16.onnx", "_int8.onnx"))]
    return str(models[0]) if len(models) == 1 else None


def _find_openvino(ov_dir: Path, name: str) -> str | None:
    """Locate a run's exported OpenVINO IR (``.xml``), converted from its ONNX.

    Mirrors the ONNX naming: the IR lives in ``openvino_models/<stem>/<stem>.xml``
    where ``<stem>`` is the ONNX stem (``<run>_best`` or ``<name>``).
    """
    for stem in (f"{name}_best", name):
        cand = ov_dir / stem / f"{stem}.xml"
        if cand.exists():
            return str(cand)
    return None


def _discover_models(commessa: str, modello: str, project_type: str) -> list:
    """List trained models from the project and its isolated comparisons.

    Handles both layouts: a run **sub-directory** holding a checkpoint
    (Ultralytics YOLO / RF-DETR, incl. ``compare`` runs) and a **flat**
    checkpoint file directly in ``models/`` (classification, SMP segmentation).
    Each entry is ``{run_name, model_type, checkpoint, onnx}`` (``onnx`` is the
    matching export or None), sorted newest first. Regardless of how a run was
    produced (normal training or ``compare``).
    """
    models_dir = ARTIFACTS / commessa / modello / "models"
    onnx_dir = ARTIFACTS / commessa / modello / "onnx_models"
    ov_dir = ARTIFACTS / commessa / modello / "openvino_models"
    found: dict[str, Path] = {}
    if models_dir.is_dir():
        for entry in models_dir.iterdir():
            if entry.is_dir():
                ckpt = _run_checkpoint(entry)
                if ckpt is not None:
                    found[entry.name] = ckpt
            elif entry.suffix.lower() in (".pt", ".pth", ".ckpt"):
                found.setdefault(entry.stem, entry)
    runs = [{"run_name": name,
             "model_type": _infer_model_type(project_type, ckpt),
             "checkpoint": str(ckpt),
             "onnx": _find_onnx(onnx_dir, name),
             "openvino": _find_openvino(ov_dir, name),
             "_mtime": ckpt.stat().st_mtime}
            for name, ckpt in found.items()]
    runs_dir = models_dir.parent / "runs"
    if runs_dir.is_dir():
        for run_dir in runs_dir.iterdir():
            name = run_dir.name
            if not (run_dir / "config.yaml").is_file():
                continue
            ckpt = _run_checkpoint(run_dir / "models")
            if ckpt is None:
                continue
            onnx_dir = run_dir / "onnx_models"
            onnx = _find_onnx(onnx_dir, name) or _find_onnx(onnx_dir, ckpt.stem)
            if onnx is None:
                onnx = _find_onnx(onnx_dir, modello) or _single_standard_onnx(onnx_dir)
            runs.append({
                "run_name": name,
                "model_type": _infer_model_type(project_type, ckpt),
                "checkpoint": str(ckpt),
                "onnx": onnx,
                "openvino": _find_openvino(run_dir / "openvino_models", name),
                "run_dir": run_dir,
                "_mtime": ckpt.stat().st_mtime,
            })
    runs.sort(key=lambda r: r["_mtime"], reverse=True)
    for r in runs:
        r.pop("_mtime", None)
    return runs


def _run_context(run: dict | None) -> dict:
    if run and "run_dir" in run:
        return {"run_dir": run["run_dir"]}
    return {}


def cmd_info(commessa: str | None = None, modello: str | None = None) -> None:
    """Show the resolved project paths and trained runs."""
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        return
    model = model_selector.choose_model(commessa, modello)
    if not model:
        return

    modello = model["model"]
    project_dir = DATA / commessa / modello
    print(f"Project: {commessa}/{modello} ({model['type']})")
    print(f"Dataset: {(project_dir / 'dataset').resolve()}")
    config_file = model.get("config_file") or project_dir / "config.yaml"
    print(f"Config: {(DATA / config_file).resolve()}")
    print(f"Artifacts: {(ARTIFACTS / commessa / modello).resolve()}")
    runs = _discover_models(commessa, modello, model["type"])
    if not runs:
        print("No trained runs found.")
    for run in runs:
        print(f"Run {run['run_name']}: {run['checkpoint']}")


def _select_run(runs: list, modello: str, run_arg: str | None,
                non_interactive: bool):
    """Choose which trained model (a ``_discover_models`` entry) to use.

    Returns the chosen run dict, or None to let the task script fall back to its
    own newest-checkpoint default. ``run_arg`` matches a run by name (exact or
    substring, so ``rfdetr_nano`` finds ``cmp_rfdetr_nano``). A single model is
    returned without a prompt; with several, the interactive path lists them
    (newest first, default = newest); non-interactive without ``run_arg`` yields
    None (unchanged default behaviour).
    """
    if not runs:
        if run_arg:
            print(f"[WARN] No model '{run_arg}' in models/; using the project default.")
        return None
    if run_arg:
        for r in runs:
            if run_arg == r["run_name"] or run_arg in r["run_name"]:
                print(f"[INFO] Model: {r['run_name']} ({r['model_type']}).")
                return r
        print(f"[WARN] No model '{run_arg}' in models/; using the project default.")
        return None
    if non_interactive:
        return None
    if len(runs) == 1:
        return runs[0]
    print(f"\nAvailable models for '{modello}' (in models/):")
    for i, r in enumerate(runs, 1):
        tag = "  <- newest" if i == 1 else ""
        print(f"  [{i}] {r['run_name']}  ({r['model_type']}){tag}")
    raw = input(f"Which model? [1-{len(runs)}, Enter = 1]: ").strip()
    idx = int(raw) if raw.isdigit() and 1 <= int(raw) <= len(runs) else 1
    r = runs[idx - 1]
    print(f"[INFO] Model: {r['run_name']} ({r['model_type']}).")
    return r


# Backends whose test script accepts an ONNX file via --model-path (Ultralytics
# loads .onnx natively; the segmentation, classification and RF-DETR-detection
# scripts infer the engine from the extension). RF-DETR *segmentation* ONNX
# (masks) is not supported yet.
_ONNX_TESTABLE = {"object_detection", "yolo_segmentation", "segmentation",
                  "classification", "object_detection_rfdetr", "anomaly_detection"}

# Backends whose test script runs the OpenVINO IR (.xml) via --model-path.
# Ultralytics YOLO runs the IR wrapped in its *_openvino_model layout; the
# classification / RF-DETR / SMP-segmentation scripts run it via the OpenVINO
# runtime directly (reusing their own postprocessing).
_OPENVINO_TESTABLE = {"classification", "object_detection_rfdetr",
                      "object_detection", "yolo_segmentation", "segmentation"}


def cmd_compare(commessa: str | None = None, modello: str | None = None,
                backends_arg: str | None = None, epochs: int | None = None) -> None:
    """Train several backends on the same dataset and compare them (decision tool).

    Answers "which model is better for my data?": trains each backend
    sequentially on the project's labelled dataset (same split via a shared
    seed, same epochs), then reports mAP, inference latency and model size plus
    a trade-off verdict. Sequential by design — two trainings on one GPU would
    contend for VRAM/compute and corrupt the timing.

    Every backend trains for the same number of epochs (shared ``--epochs``, or
    :data:`DEFAULT_COMPARE_EPOCHS`) — otherwise each backend would fall back to
    its own template default (YOLO 2 vs RF-DETR 50) and the comparison would be
    meaningless.
    """
    interactive = commessa is None
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("No project selected.")
        return
    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")

    if not backends_arg:
        backends_arg = input(
            "\nNOTE: 'compare' TRAINS every backend from scratch, sequentially (one GPU), "
            "then compares them — it can take a long time.\n"
            "Backends to compare, comma-separated.\n"
            "  YOLO:  yolo11n / yolov8s / yolov5m / yolov9c ...  "
            "(v5/v8/v9/v10/v11, size n<s<m<l<x; -seg ONLY v8/v11: yolo11n-seg, yolov8s-seg)\n"
            "  RF-DETR:  rfdetr_atto|femto|pico|nano|small|medium|large  "
            "(rfdetr_seg_* for segmentation)\n"
            "  e.g. detection:    yolo11n,yolov8n,rfdetr_nano\n"
            "  e.g. segmentation: yolo11n-seg,rfdetr_seg_nano\n> "
        ).strip()
    backend_list = [b.strip() for b in backends_arg.split(",") if b.strip()]
    ok, task = compare_utils.is_comparable_set(backend_list)
    if not ok:
        print("[ERROR] Need >=2 backends of the same family (all detection "
              "or all segmentation). E.g.: yolo11n,rfdetr_nano")
        return

    # Pre-flight 1 — catch unusable model strings before the long GPU run
    # (e.g. yolov5n-seg: YOLO segmentation is v8/v11 only).
    bad = [msg for b in backend_list if (msg := compare_utils.invalid_backend_reason(b))]
    if bad:
        print("[ERROR] Invalid backends:")
        for msg in bad:
            print(f"  - {msg}")
        return

    # Pre-flight 2 — compare needs YOLO-format labels (box for detection, polygons
    # for segmentation) in dataset/labels/. A PyTorch semantic-segmentation project
    # ships raster masks/ instead and is a different, non-comparable data format.
    dataset_dir = DATA / commessa / modello / "dataset"
    labels_dir = dataset_dir / "labels"
    if not (labels_dir.is_dir() and any(labels_dir.glob("*.txt"))):
        print(f"[ERROR] No YOLO labels (.txt) found in {labels_dir}.")
        if (dataset_dir / "masks").is_dir():
            print("  This project uses raster MASKS (PyTorch semantic segmentation),")
            print("  a different format. YOLO/RF-DETR instance segmentation needs POLYGON")
            print("  labels in dataset/labels/ — the two formats are not comparable.")
        else:
            print("  compare needs a dataset with YOLO labels in dataset/labels/ "
                  "(boxes for detection, polygons for segmentation).")
        return

    cfg_path = DATA / commessa / modello / "config.yaml"
    if not cfg_path.exists():
        print(f"[ERROR] config.yaml not found: {cfg_path}")
        return
    base_config = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    artifacts_root = ARTIFACTS / commessa / modello

    # Shared epoch count — the same for every backend, or the comparison is unfair
    # (each template default differs). Prompt in the menu; default when scripted.
    if epochs is None:
        if interactive:
            raw = input(f"\nEpochs per EACH backend (fair comparison) "
                        f"[{DEFAULT_COMPARE_EPOCHS}]: ").strip()
            epochs = int(raw) if raw.isdigit() and int(raw) > 0 else DEFAULT_COMPARE_EPOCHS
        else:
            epochs = DEFAULT_COMPARE_EPOCHS

    print(f"\n--- COMPARISON {task} — {epochs} epochs/backend: {', '.join(backend_list)} ---")
    print("SEQUENTIAL TRAINING of each backend, then comparison (one GPU: parallel "
          "would OOM and skew the timing).\n")

    comparison_id = uuid4().hex[:12]
    split = base_config.get("auto_split") or {}
    results: list = []
    for index, backend in enumerate(backend_list, start=1):
        model_type = compare_utils.model_type_for_backend(backend)
        be = backends.get_backend(model_type)
        env = backends.env_for(model_type, None)
        slug = re.sub(r"[^a-zA-Z0-9_-]", "_", backend)[:40]
        run_name = f"cmp_{slug}_{comparison_id}_{index}"
        run_dir = (artifacts_root / "runs" / run_name).resolve()
        run_dir.mkdir(parents=True)
        cfg = compare_utils.build_backend_config(
            model_type, backend, base_config, run_name, TEMPLATES,
            epochs=epochs, seed=int(split.get("seed", 42)),
        )
        cfg["auto_split"].update({
            "val_split": split.get("val_split", 0.1),
            "test_split": split.get("test_split", 0.0),
        })
        (run_dir / "config.yaml").write_text(
            yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8",
        )
        row = {"backend": backend, "model_type": model_type, "run_name": run_name,
               "run_dir": str(run_dir)}
        results.append(row)
        print(f"\n=== [{backend}] type={model_type} env={env} run={run_name} ===")
        rc = cli_utils.run_in_env(env, be.train_path, [commessa, modello], run_dir=run_dir)
        ckpt = _run_checkpoint(run_dir / "models")
        if rc or not ckpt:
            print(f"[WARN] No usable training result for '{backend}' (exit code {rc}).")
            continue
        row["checkpoint"] = str(ckpt)
        row["size_mb"] = ckpt.stat().st_size / (1024 * 1024)
        if be.evaluate_path:
            rc = cli_utils.run_in_env(
                env, be.evaluate_path, [commessa, modello, "--model-path", str(ckpt)],
                run_dir=run_dir,
            )
            metrics_json = run_dir / "metrics" / "metrics.json"
            if rc == 0 and metrics_json.is_file():
                metrics = json.loads(metrics_json.read_text(encoding="utf-8")).get("metrics", {})
                row["mAP50"] = metrics.get("mAP50")
                row["mAP50_95"] = metrics.get("mAP50-95")
                row["preprocessing_ms_per_image"] = metrics.get("preprocessing_ms_per_image")
                row["ms_per_image"] = metrics.get("inference_ms_per_image")
                row["postprocessing_ms_per_image"] = metrics.get("postprocessing_ms_per_image")

    if not results:
        print("[ERROR] No results collected.")
        return

    table = compare_utils.render_table(task, commessa, modello, results)
    verdict = compare_utils.verdict(results)
    print("\n" + table + "\n\n" + verdict)

    # Persist the comparison report.
    out_dir = artifacts_root / "compare" / comparison_id
    out_dir.mkdir(parents=True)
    (out_dir / "comparison.json").write_text(
        json.dumps({"task": task, "commessa": commessa, "modello": modello,
                    "results": results}, indent=2), encoding="utf-8")
    (out_dir / "comparison.md").write_text(
        f"# Comparison {commessa}/{modello} ({task})\n\n```\n{table}\n```\n\n{verdict}\n",
        encoding="utf-8")
    print(f"\nReport: {out_dir / 'comparison.md'}")


def cmd_export_dataset(commessa: str | None = None, modello: str | None = None) -> None:
    """Export a project's YOLO-labelled dataset to COCO format."""
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("No project selected.")
        return

    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")

    out_dir = ARTIFACTS / commessa / modello / "coco_export"
    script = SCRIPTS / "object_detection_rfdetr" / "export_dataset.py"
    # Runs in the rfdetr env (it provides `supervision`, which does the conversion).
    cli_utils.run_in_env(
        "object_detection_rfdetr", script,
        [commessa, modello, "--format", "coco", "--out", str(out_dir)],
    )


def _set_names_nc(cfg_path: Path, names: dict) -> None:
    """Rewrite the ``names``/``nc`` fields of an instance-seg config.yaml."""
    if not cfg_path.exists():
        return
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg["names"] = names
    cfg["nc"] = len(names)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _scaffold_iseg_project(commessa: str, source: str, target: str,
                           project_type: str, n_classes: int) -> Path | None:
    """Create an instance-seg project and copy the source images into it.

    Scaffolds ``<commessa>/<target>`` (type ``project_type``), copies the source
    segmentation project's images into its ``dataset/images/`` and sets
    ``names``/``nc`` from the class count. Returns the new labels dir (where the
    converter should write) or None on failure.
    """
    src_images = DATA / commessa / source / "dataset" / "images"
    if not src_images.is_dir():
        print(f"[ERROR] Source images not found: {src_images}")
        return None

    print(f"[SCAFFOLD] New instance-seg project '{target}' (type {project_type})...")
    for log in create_project.scaffold_project(commessa, target, project_type):
        print(log)

    dst_dataset = DATA / commessa / target / "dataset"
    dst_images = dst_dataset / "images"
    dst_images.mkdir(parents=True, exist_ok=True)
    copied = 0
    for img in sorted(src_images.iterdir()):
        if img.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            shutil.copy2(img, dst_images / img.name)
            copied += 1
    print(f"[SCAFFOLD] Copied {copied} images into {dst_images}")

    names = ({0: "object"} if n_classes == 1
             else {i: f"class_{i}" for i in range(n_classes)})
    _set_names_nc(DATA / commessa / target / "config.yaml", names)
    return dst_dataset / "labels"


def cmd_convert_masks(commessa: str | None = None, modello: str | None = None,
                      out: str | None = None, class_values: str | None = None,
                      min_area: float | None = None, epsilon: float | None = None,
                      to_project: str | None = None,
                      project_type: str | None = None) -> None:
    """Convert a segmentation project's raster masks to YOLO-seg polygon labels.

    Bridges a PyTorch semantic-segmentation dataset (``dataset/masks/``) into the
    instance-segmentation format (``dataset/labels/`` polygons), so the same data
    can feed a ``yolo_segmentation`` / ``rfdetr_segmentation`` project (and be
    used with ``compare``). Runs in the ``segmentation`` env (opencv/numpy/PIL).

    With ``to_project`` set this is a **one-shot** flow: it scaffolds a new
    instance-seg project (``project_type``, default ``yolo_segmentation``),
    copies the images and writes the converted labels straight into it, leaving a
    project that is immediately trainable / comparable (no manual copying).
    """
    interactive = commessa is None
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("No project selected.")
        return

    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")

    # In the menu, offer the one-shot flow (create a ready-to-train instance-seg
    # project) instead of just writing labels in place.
    if interactive and not to_project:
        ans = input(
            "\nCreate a NEW instance-seg project with the converted images+labels?\n"
            "  New project name (Enter = only write labels in-place): "
        ).strip()
        if ans:
            to_project = ans
            t = input("  Type [1=yolo_segmentation (default), 2=rfdetr_segmentation]: ").strip()
            project_type = "rfdetr_segmentation" if t == "2" else "yolo_segmentation"

    # One-shot mode: build the destination instance-seg project first, then aim
    # the converter's --out at its labels folder.
    if to_project:
        if to_project == modello:
            print("[ERROR] --to-project must have a different name from the source.")
            return
        ptype = project_type or "yolo_segmentation"
        if ptype not in ("yolo_segmentation", "rfdetr_segmentation"):
            print(f"[ERROR] invalid --type: {ptype} "
                  "(use yolo_segmentation or rfdetr_segmentation).")
            return
        n_classes = len([v for v in class_values.split(",") if v.strip()]) if class_values else 1
        labels_dir = _scaffold_iseg_project(commessa, modello, to_project, ptype, n_classes)
        if labels_dir is None:
            return
        out = str(labels_dir)

    script = SCRIPTS / "mask_to_polygon.py"
    extra: list[str] = [commessa, modello]
    if out:
        extra += ["--out", out]
    if class_values:
        extra += ["--class-values", class_values]
    if min_area is not None:
        extra += ["--min-area", str(min_area)]
    if epsilon is not None:
        extra += ["--epsilon", str(epsilon)]
    rc = cli_utils.run_in_env("segmentation", script, extra)

    if to_project and rc == 0:
        print(f"\n[OK] Instance-seg project ready: {commessa}/{to_project}")
        print(f"  Compare the seg backends with:  vision compare {commessa} {to_project} "
              "--backends yolo11n-seg,rfdetr_seg_nano")


def cmd_check_dataset(commessa: str | None = None, modello: str | None = None) -> None:
    """Validate a project's dataset for its task before training.

    Reports blocking errors (missing/empty folders, malformed or out-of-range
    YOLO labels, corrupt images) and non-blocking warnings (images without
    labels, class-count mismatch, masks without an image), so a broken dataset
    is caught in seconds instead of after a wasted training run.
    """
    non_interactive = modello is not None
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("No project selected.")
        return
    model = model_selector.choose_model(commessa, modello)
    if not model:
        if non_interactive:
            raise SystemExit(1)
        return
    modello = model.get("model")
    model_type = model.get("type")

    project_dir = DATA / commessa / modello
    cfg_path = project_dir / "config.yaml"
    config: dict = {}
    if cfg_path.exists():
        try:
            config = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            print(f"[WARN] config.yaml not readable ({exc}); proceeding without num_classes.")

    report = dataset_check.check_dataset(model_type, project_dir, config)
    print(dataset_check.render(report, f"{commessa}/{modello} ({model_type})"))
    if non_interactive and not report.ok:
        raise SystemExit(1)


# COCO-pretrained demo backends for the UI: backend -> (env, predictor, default variant).
_UI_DEMO_BACKENDS = {
    "yolo": ("object_detection", "object_detection/predictor.py", "yolo11n"),
    "rfdetr": ("object_detection_rfdetr", "object_detection_rfdetr/predictor.py", "nano"),
}


def _cmd_ui_demo(backend: str | None, variant: str | None, task: str, port: int) -> None:
    """Launch the UI on a COCO-pretrained model (no project/training)."""
    interactive = backend is None
    if backend is None:
        b = input("\nPretrained model (COCO):\n  [1] YOLO (default)\n  [2] RF-DETR\n"
                  "Number [1-2, Enter = 1]: ").strip()
        backend = "rfdetr" if b == "2" else "yolo"
    if backend not in _UI_DEMO_BACKENDS:
        print(f"[ERROR] Invalid demo backend: {backend} (use yolo or rfdetr).")
        return
    if interactive:
        t = input("Task:\n  [1] detection (default)\n  [2] segmentation\n"
                  "Number [1-2, Enter = 1]: ").strip()
        task = "segmentation" if t == "2" else "detection"
    if task not in ("detection", "segmentation"):
        task = "detection"
    env, predictor_rel, default_variant = _UI_DEMO_BACKENDS[backend]
    if interactive and backend == "rfdetr" and not variant:
        variant = _prompt_demo_variant(backend, task, default_variant)
    variant = variant or default_variant
    ui_app = SCRIPTS / "ui_app.py"
    print(f"\n COCO DEMO — backend: {backend} | variant: {variant} | task: {task}\n"
          f" UI: http://127.0.0.1:{port}  (Ctrl+C to stop)\n")
    cli_utils.run_streamlit(
        env, ui_app,
        ["--predictor", str(SCRIPTS / predictor_rel), "--demo",
         "--backend", backend, "--variant", variant, "--task", task],
        port=port,
    )


def cmd_ui(commessa: str | None = None, modello: str | None = None,
           port: int = 8501, run: str | None = None, demo: bool = False,
           backend: str | None = None, variant: str | None = None,
           task: str = "detection") -> None:
    """Launch the Streamlit UI (upload an image -> visual output).

    Two modes: a trained **project** model (resolved/discovered like ``test`` /
    ``export-onnx``, exported artefact preferred: ONNX -> OpenVINO -> checkpoint;
    anomaly from its exported ONNX + metadata), or a COCO-pretrained **demo**
    (``--demo``, no project). The UI is blocking: Ctrl+C returns to the menu.
    """
    # Offer project vs COCO demo up front (interactive, when nothing is preset).
    if not demo and commessa is None and backend is None:
        choice = input("\nWhat do you want to test in the UI?\n"
                       "  [1] a model from one of your projects (default)\n"
                       "  [2] a COCO-pretrained model (demo, no project)\n"
                       "Number [1-2, Enter = 1]: ").strip()
        demo = choice == "2"
    if demo:
        _cmd_ui_demo(backend, variant, task, port)
        return

    non_interactive = modello is not None
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("No project selected.")
        return
    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")
    project_type = model.get("type")

    chosen = None
    runs = _discover_models(commessa, modello, project_type)
    chosen = _select_run(runs, modello, run, non_interactive) or (runs[0] if runs else None)
    if project_type == "anomaly_detection":
        model_type = project_type
        model_file = chosen.get("onnx") if chosen else None
        if not model_file:
            onnx = ARTIFACTS / commessa / modello / "onnx_models" / f"{modello}.onnx"
            if not onnx.is_file():
                print(f"[ERROR] anomaly ONNX not found: {onnx}")
                return
            model_file = str(onnx)
    else:
        if not chosen:
            print(f"[ERROR] No checkpoint found for {commessa}/{modello}. Train a model first.")
            return
        model_type = chosen["model_type"]
        model_file = chosen["checkpoint"]
        if model_type != "rfdetr_segmentation":
            model_file = chosen.get("onnx") or chosen.get("openvino") or model_file

    backend = backends.get_backend(model_type)
    if backend is None or backend.predictor_path is None:
        print(f"Type '{model_type}' has no dedicated UI.")
        return
    env_hint = None if chosen and chosen.get("run_dir") else model.get("env")
    env = backends.env_for(model_type, env_hint)
    ui_app = SCRIPTS / "ui_app.py"
    print(f"\n Project: {commessa}\n Model: {modello}\n Type: {model_type}\n"
          f" Model file: {model_file}\n UI: http://127.0.0.1:{port}  (Ctrl+C to stop)\n")
    cli_utils.run_streamlit(
        env, ui_app,
        ["--predictor", str(backend.predictor_path), "--commessa", commessa,
         "--modello", modello, "--model-file", model_file],
        port=port, **_run_context(chosen),
    )


def _export_onnx_interactive() -> None:
    print("1. Trained project checkpoint")
    print("2. Pretrained Ultralytics YOLO model")
    print("3. Pretrained RF-DETR detection model")
    source = input("Model source [1/2/3] (Enter = 1): ").strip()
    if source in ("", "1"):
        cmd_export_onnx()
        return
    if source not in ("2", "3"):
        print("[ERROR] Choose model source 1, 2, or 3.")
        return

    rfdetr = source == "3"
    if rfdetr:
        variant = input(f"RF-DETR variant [{'/'.join(DETECTION_VARIANTS)}] (Enter = atto): ").strip().lower() or "atto"
        if variant not in DETECTION_VARIANTS:
            print("[ERROR] Unknown RF-DETR variant.")
            return
        model_name = f"rf-detr-{variant}"
        backend_type = "object_detection_rfdetr"
    else:
        task = input("Task [detection/segmentation] (Enter = detection): ").strip().lower() or "detection"
        if task not in ("detection", "segmentation"):
            print("[ERROR] Choose detection or segmentation.")
            return
        examples = "yolo11n, yolo11s, yolov8n, yolov8s"
        model_name = input(f"Ultralytics model name (for example {examples}): ").strip() or "yolo11n"
        if task == "segmentation" and "-seg" not in model_name.lower():
            model_name += "-seg"
        backend_type = "yolo_segmentation" if task == "segmentation" else "object_detection"

    formats = ["fp32", "fp16", "int8"]
    if rfdetr and variant in ("atto", "femto", "pico"):
        formats.append("compact-cpu")
    precision = input(f"ONNX format [{'/'.join(formats)}] (Enter = fp32): ").strip().lower() or "fp32"
    if precision not in formats:
        print("[ERROR] Unsupported ONNX format.")
        return
    calibration = []
    if precision == "int8":
        images = input("Calibration image folder: ").strip().strip('"')
        if not images or not Path(images).is_dir():
            print("[ERROR] Select an existing calibration image folder.")
            return
        calibration = ["--calibration-images", str(Path(images).resolve()), "--backend", backend_type]
    default = ARTIFACTS / "pretrained" / f"{model_name.replace('/', '_')}_{precision}.onnx"
    destination = input(f"Output ONNX file (Enter = {default}): ").strip().strip('"')
    output = Path(destination or default).resolve()
    if output.suffix.lower() != ".onnx":
        print("[ERROR] Choose an output file with the .onnx extension.")
        return
    if output.exists() and input("Replace existing ONNX file? [y/N]: ").strip().lower() != "y":
        return

    backend = backends.get_backend(backend_type)
    env = backends.env_for(backend_type, None)
    with TemporaryDirectory() as scratch:
        standard = Path(scratch) / "standard.onnx" if precision in ("fp16", "int8") else output
        if rfdetr:
            args = ["--pretrained", variant, "--output", str(standard)]
        else:
            args = ["--pretrained", model_name, "--task",
                    "segmentation" if backend_type == "yolo_segmentation" else "detection",
                    "--output", str(standard)]
        if precision == "compact-cpu":
            args.append("--compact-cpu")
        if cli_utils.run_in_env(env, backend.export_path, args):
            print("[ERROR] Pretrained model export failed.")
            return
        if standard != output:
            output.parent.mkdir(parents=True, exist_ok=True)
            if cli_utils.run_in_env(env, SCRIPTS / "onnx_precision.py",
                                    [str(standard), str(output), precision, *calibration]):
                print("[ERROR] ONNX precision conversion failed.")
                return
    print(f"Pretrained {model_name} exported to {output}")


@input_scope()
def cmd_export_onnx(commessa: str | None = None, modello: str | None = None, *,
                    run: str | None = None, compact_cpu: bool = False,
                    size_limit_bytes: int | None = None, precision: str | None = None,
                    calibration_npz: str | None = None, calibration_images: str | None = None) -> None:
    """Export a trained model to ONNX via the backend's export script.

    The model is resolved in-process (``model_selector``) and the checkpoint is
    chosen with the same run discovery used by ``test``/``evaluate`` — so a
    ``compare``-produced RF-DETR run in a YOLO project is exportable too — then
    the backend's ``export.py`` is launched in its env with the checkpoint. No
    stdout handshake: the CLI knows the model type and checkpoint directly.
    """
    if size_limit_bytes is not None and (not compact_cpu or size_limit_bytes <= 0):
        raise SystemExit("--size-limit-bytes requires --compact-cpu and a positive value.")
    if precision is None and commessa is None:
        raw = input("ONNX precision [fp32/fp16/int8] (Enter = fp32): ").strip().lower()
        precision = raw or "fp32"
        if precision == "int8":
            calibration_images = input("Calibration image folder (Enter = validation split): ").strip().strip('"')
    precision = precision or "fp32"
    if precision not in {"fp32", "fp16", "int8"}:
        raise SystemExit("ONNX precision must be fp32, fp16, or int8.")
    if compact_cpu and precision != "fp32":
        raise SystemExit("--compact-cpu uses its own quantization recipe.")
    if calibration_npz and not Path(calibration_npz).is_file():
        raise SystemExit("--calibration-npz must point to a tensor archive.")
    if calibration_images and not Path(calibration_images).is_dir():
        raise SystemExit("--calibration-images must point to an image folder.")
    non_interactive = modello is not None
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("No project selected.")
        return

    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")
    project_type = model.get("type")

    runs = _discover_models(commessa, modello, project_type)
    if not runs:
        print(f"[ERROR] No checkpoint found in artifacts/{commessa}/{modello}/models. "
              "Train a model first.")
        return
    chosen = _select_run(runs, modello, run, non_interactive)
    if run and chosen is None:
        raise SystemExit(f"No trained run matches '{run}'.")
    chosen = chosen or runs[0]
    model_type = chosen["model_type"]

    if compact_cpu and model_type != "object_detection_rfdetr":
        raise SystemExit("--compact-cpu requires an RF-DETR detection checkpoint.")
    backend = backends.get_backend(model_type)
    if backend is None:
        print(f"ERROR: no ONNX export for type '{model_type}'.")
        return
    env_hint = None if chosen and chosen.get("run_dir") else model.get("env")
    env = backends.env_for(model_type, env_hint)
    print(f"\n Project: {commessa}\n Model: {modello}\n Type: {model_type}\n"
          f" Checkpoint: {chosen['checkpoint']}\n")
    args = [commessa, modello, chosen["checkpoint"]]
    if compact_cpu:
        args.append("--compact-cpu")
    if size_limit_bytes is not None:
        args.extend(["--size-limit-bytes", str(size_limit_bytes)])
    if precision == "fp32":
        if backend.export_path is None:
            print(f"This backend exports ONNX during training. Existing ONNX: {chosen.get('onnx')}")
            return
        status = cli_utils.run_in_env(env, backend.export_path, args, **_run_context(chosen))
        if status and non_interactive:
            raise SystemExit(status)
        return

    onnx_dir = (chosen.get("run_dir") or ARTIFACTS / commessa / modello) / "onnx_models"
    stems = [chosen["run_name"], Path(chosen["checkpoint"]).stem]
    if model_type == "anomaly_detection":
        stems.append(modello)
    source = next((path for stem in stems if (path := _find_onnx(onnx_dir, stem, compact=False))), None)
    if source is None and chosen.get("run_dir"):
        source = _single_standard_onnx(onnx_dir)
    if source is None and backend.export_path is not None:
        status = cli_utils.run_in_env(env, backend.export_path, args, **_run_context(chosen))
        if status:
            if non_interactive:
                raise SystemExit(status)
            return
        source = next((path for stem in stems if (path := _find_onnx(onnx_dir, stem, compact=False))), None)
        if source is None and chosen.get("run_dir"):
            source = _single_standard_onnx(onnx_dir)
    if source is None:
        raise SystemExit("No standard ONNX was found for this run.")
    output = onnx_dir / f"{chosen['run_name']}_{precision}.onnx"
    convert_args = [source, str(output), precision]
    if precision == "int8":
        if calibration_npz:
            convert_args.extend(["--calibration-npz", str(Path(calibration_npz).resolve())])
        else:
            if calibration_images:
                images = Path(calibration_images).resolve()
            elif chosen.get("run_dir"):
                images = run_split_dir(DATA / commessa / modello, chosen["run_dir"]) / "val"
                if not images.is_dir():
                    images = DATA / commessa / modello / "dataset" / "val"
            else:
                images = _val_split_dir(commessa, modello)
                if not images.is_dir():
                    images = DATA / commessa / modello / "dataset" / "val"
            if not images.is_dir():
                raise SystemExit("No validation split found. Provide --calibration-images or --calibration-npz.")
            convert_args.extend(["--calibration-images", str(_test_images_source(images)), "--backend", model_type])
    status = cli_utils.run_in_env(env, SCRIPTS / "onnx_precision.py", convert_args)
    if status and non_interactive:
        raise SystemExit(status)


def _export_openvino_interactive() -> None:
    print("1. Trained project checkpoint")
    print("2. Pretrained Ultralytics YOLO model")
    print("3. Pretrained RF-DETR detection model")
    source_choice = input("Model source [1/2/3] (Enter = 1): ").strip()
    if source_choice in ("", "1"):
        cmd_export_openvino()
        return
    if source_choice not in ("2", "3"):
        print("[ERROR] Choose model source 1, 2, or 3.")
        return
    rfdetr = source_choice == "3"
    if rfdetr:
        variant = input(
            f"RF-DETR variant [{'/'.join(DETECTION_VARIANTS)}] (Enter = atto): "
        ).strip().lower() or "atto"
        if variant not in DETECTION_VARIANTS:
            print("[ERROR] Unknown RF-DETR variant.")
            return
        model_name = f"rf-detr-{variant}"
        backend_type = "object_detection_rfdetr"
    else:
        task = input("Task [detection/segmentation] (Enter = detection): ").strip().lower() or "detection"
        if task not in ("detection", "segmentation"):
            print("[ERROR] Choose detection or segmentation.")
            return
        model_name = input(
            "Ultralytics model name (for example yolo11n, yolo11n-seg): "
        ).strip() or "yolo11n"
        if task == "segmentation" and "-seg" not in model_name.lower():
            model_name += "-seg"
        backend_type = "yolo_segmentation" if task == "segmentation" else "object_detection"
    precision = input("OpenVINO precision [fp32/fp16/int8] (Enter = fp16): ").strip().lower() or "fp16"
    if precision not in {"fp32", "fp16", "int8"}:
        print("[ERROR] OpenVINO precision must be fp32, fp16, or int8.")
        return
    images = None
    if precision == "int8":
        raw_images = input("Calibration image folder: ").strip().strip('"')
        images = Path(raw_images).expanduser().resolve() if raw_images else None
        if images is None or not images.is_dir():
            print("[ERROR] Select an existing calibration image folder.")
            return
    stem = model_name.replace("/", "_").replace("\\", "_")
    default = ARTIFACTS / "pretrained" / "openvino_models" / stem / f"{stem}.xml"
    destination = input(f"Output OpenVINO .xml file (Enter = {default}): ").strip().strip('"')
    output = Path(destination or default).expanduser().resolve()
    if output.suffix.lower() != ".xml":
        print("[ERROR] Choose an output file with the .xml extension.")
        return
    if output.exists() and input("Replace existing OpenVINO model? [y/N]: ").strip().lower() != "y":
        return
    backend = backends.get_backend(backend_type)
    with TemporaryDirectory() as scratch:
        onnx_source = Path(scratch) / "standard.onnx"
        if rfdetr:
            args = ["--pretrained", variant, "--output", str(onnx_source)]
        else:
            args = ["--pretrained", model_name, "--task", task, "--output", str(onnx_source)]
        status = cli_utils.run_in_env(backends.env_for(backend_type, None), backend.export_path, args)
        if status:
            raise SystemExit(status)
        _export_openvino_ir(onnx_source, output, precision, backend_type, images)



@input_scope()
def cmd_export_openvino(commessa: str | None = None, modello: str | None = None, *,
                        run: str | None = None, precision: str | None = None,
                        calibration_images: str | None = None) -> None:
    """Export a project checkpoint to OpenVINO through its standard ONNX model."""
    interactive = modello is None
    if precision is None and interactive:
        precision = input("OpenVINO precision [fp32/fp16/int8] (Enter = fp16): ").strip().lower() or "fp16"
    precision = precision or "fp16"
    if precision not in {"fp32", "fp16", "int8"}:
        raise SystemExit("OpenVINO precision must be fp32, fp16, or int8.")
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("No project selected.")
        return
    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model["model"]
    runs = _discover_models(commessa, modello, model["type"])
    if not runs:
        raise SystemExit(f"No trained checkpoint found for {commessa}/{modello}.")
    chosen = _select_run(runs, modello, run, not interactive)
    if run and chosen is None:
        raise SystemExit(f"No trained run matches '{run}'.")
    chosen = chosen or runs[0]
    model_type = chosen["model_type"]
    backend = backends.get_backend(model_type)
    if backend is None:
        raise SystemExit(f"No OpenVINO export backend for '{model_type}'.")
    env = backends.env_for(model_type, None if chosen.get("run_dir") else model.get("env"))
    onnx_dir = (chosen.get("run_dir") or ARTIFACTS / commessa / modello) / "onnx_models"
    stems = (chosen["run_name"], Path(chosen["checkpoint"]).stem, modello)
    source = next((path for stem in stems if (path := _find_onnx(onnx_dir, stem, compact=False))), None)
    source = source or _single_standard_onnx(onnx_dir)
    if source is None and backend.export_path is not None:
        status = cli_utils.run_in_env(
            env, backend.export_path, [commessa, modello, chosen["checkpoint"]],
            **_run_context(chosen),
        )
        if status:
            raise SystemExit(status)
        source = next((path for stem in stems if (path := _find_onnx(onnx_dir, stem, compact=False))), None)
        source = source or _single_standard_onnx(onnx_dir)
    if source is None:
        raise SystemExit("No standard ONNX model was found for this run.")
    images = None
    if precision == "int8":
        if interactive and not calibration_images:
            calibration_images = input("Calibration image folder (Enter = validation split): ").strip().strip('"')
        if calibration_images:
            images = Path(calibration_images).expanduser().resolve()
        elif chosen.get("run_dir"):
            images = run_split_dir(DATA / commessa / modello, chosen["run_dir"]) / "val"
            if not images.is_dir():
                images = DATA / commessa / modello / "dataset" / "val"
        else:
            images = _val_split_dir(commessa, modello)
        if not images.is_dir():
            raise SystemExit("No calibration images found. Provide --calibration-images.")
        images = _test_images_source(images)
    root = (chosen.get("run_dir") or ARTIFACTS / commessa / modello) / "openvino_models"
    stem = Path(source).stem
    output = root / stem / f"{stem}.xml"
    _export_openvino_ir(Path(source), output, precision, model_type, images)


def _export_openvino_ir(source: Path, output: Path, precision: str,
                        model_type: str, images: Path | None = None) -> None:
    script = SCRIPTS / "openvino_export" / "export_openvino_model.py"
    status = cli_utils.run_in_env(
        "openvino_env", script,
        ["--source", str(source), "--output", str(output),
         "--precision", "fp16" if precision == "int8" else precision],
    )
    if status:
        raise SystemExit(status)
    print(f"OpenVINO model saved to: {output}")
    if precision != "int8":
        return
    if images is None or not images.is_dir():
        raise SystemExit("INT8 requires a calibration image folder.")
    quantized = output.with_name(f"{output.stem}_int8.xml")
    backend = backends.get_backend(model_type)
    normalization = backend.calib_normalization if backend else "imagenet"
    status = cli_utils.run_in_env(
        "openvino_quant", SCRIPTS / "openvino_export" / "quant_openvino.py",
        ["--model", str(output), "--val_dataset", str(images),
         "--output_dir", str(output.parent), "--model_name", output.stem,
         "--output", str(quantized), "--normalization", normalization,
         "--backend", model_type],
    )
    if status:
        raise SystemExit(status)
    print(f"OpenVINO INT8 saved to: {quantized}")

def cmd_dvc_save() -> None:
    """Version dataset changes via dvc_manager.py."""
    print("Saving data changes with DVC...")
    cli_utils.run_in_env("engine", SCRIPTS / "dvc_manager.py", [], cwd=Path(PATHS["ai_engine_root"]))


def cmd_preprocessing() -> None:
    cli_utils.run_in_env(
        "preprocessing", SCRIPTS / "tools" / "preprocessing-tool" / "src" / "app.py", []
    )


def cmd_labeling() -> None:
    print("\n" + "=" * 47)
    print(" Choose the labeling type:")
    print("=" * 47)
    print("  1. Object Detection (labelImg)")
    print("  2. Segmentation (Mask Painter)")
    choice = input("Number (1-2) or Enter to cancel: ").strip()
    if choice == "1":
        cli_utils.run_in_env("labelimg", SCRIPTS / "launch_labelimg.py", [])
    elif choice == "2":
        mp_dir = SCRIPTS / "tools" / "mask-painter"
        cli_utils.run_in_env("mask_painter", mp_dir / "main.py", [], cwd=mp_dir)


# ---------------------------------------------------------------------------
# New-project interactive flow (algorithm selection lives in the menu)
# ---------------------------------------------------------------------------

def _new_project_interactive() -> None:
    print("\n--- Create New Project ---")
    commessa = input("New project number: ").strip()
    if not commessa:
        print("[ERROR] The project number cannot be empty.")
        return
    modello = input("New model name: ").strip()
    if not modello:
        print("[ERROR] The model name cannot be empty.")
        return

    print("\nChoose the algorithm type:")
    print("  1. Classification\n  2. Object_detection\n  3. Segmentation\n  4. Anomaly_detection")
    algo = input("Enter the number (1-4): ").strip()
    model_type = ALGO_CHOICES.get(algo)
    if model_type == "object_detection":
        print("\nChoose the Object Detection backend:")
        print("  1. Ultralytics (YOLO v5/v8/v11...)\n  2. RF-DETR (Roboflow, transformer)")
        od = input("Enter the number (1-2): ").strip()
        if od == "2":
            model_type = "object_detection_rfdetr"
        elif od != "1":
            print("[ERROR] Invalid object detection choice.")
            return
    if model_type == "segmentation":
        print("\nChoose the Segmentation type:")
        print("  1. Instance Segmentation PyTorch (masks)\n"
              "  2. YOLO Segmentation Ultralytics (v8/v11-seg, polygon labels)\n"
              "  3. RF-DETR Segmentation (Roboflow, transformer, polygon labels)")
        seg = input("Enter the number (1-3): ").strip()
        if seg == "2":
            model_type = "yolo_segmentation"
        elif seg == "3":
            model_type = "rfdetr_segmentation"
        elif seg != "1":
            print("[ERROR] Invalid segmentation choice.")
            return
    if not model_type:
        print("[ERROR] Invalid choice.")
        return

    cmd_new(commessa, modello, model_type)


# ---------------------------------------------------------------------------
# Command registry — single source of truth for the CLI
# ---------------------------------------------------------------------------
#
# Each command is declared once, here, with everything the two front-ends need:
# the argparse wiring (``configure``), the parsed-args dispatch (``run``), and
# the interactive menu (``menu_key``/``menu_label`` + ``handler`` for the no-arg
# call). The subparsers, the ``args.command`` dispatch AND the menu text/dispatch
# are all derived from this list, so a command is added or changed in exactly one
# place (previously the argparse block, the if/elif dispatch and MENU_ACTIONS all
# had to be kept in sync).

@dataclass(frozen=True)
class Command:
    name: str                                        # subcommand name (e.g. "train")
    help: str
    menu_key: str                                    # position in the interactive menu
    menu_label: str
    run: Callable[[argparse.Namespace], None]        # dispatch from parsed args
    handler: Callable[..., None]                      # no-arg call for the menu
    configure: Callable[[argparse.ArgumentParser], None] = lambda p: None
    menu_handler: Callable[[], None] | None = None   # overrides the no-arg menu call

    def menu_run(self) -> None:
        (self.menu_handler or self.handler)()


_PICK_HELP = "Model name from ml_pipeline.yaml; skips the interactive picker."


def _cfg_export_onnx(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--run", help="Select a trained run by name or substring.")
    p.add_argument("--compact-cpu", action="store_true",
                   help="Export compact batch-1 CPU ONNX for RF-DETR Atto, Femto, or Pico.")
    p.add_argument("--size-limit-bytes", type=int, help="Maximum compact ONNX file size in bytes.")
    p.add_argument("--precision", choices=["fp32", "fp16", "int8"], help="Standard ONNX precision (default: fp32).")
    calibration = p.add_mutually_exclusive_group()
    calibration.add_argument("--calibration-npz", help="Preprocessed input tensors for INT8 calibration.")
    calibration.add_argument("--calibration-images", help="INT8 calibration image folder (default: validation split).")


def _cfg_export_openvino(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--run", help="Select a trained run by name or substring.")
    p.add_argument("--precision", choices=["fp32", "fp16", "int8"], default="fp16",
                   help="OpenVINO IR precision (default: fp16).")
    p.add_argument("--calibration-images", help="INT8 calibration image folder (default: validation split).")


def _add_commessa_modello(p: argparse.ArgumentParser, modello: bool = True) -> None:
    """Add the optional ``commessa [modello]`` positionals shared by most commands."""
    p.add_argument("commessa", nargs="?")
    if modello:
        p.add_argument("modello", nargs="?", help=_PICK_HELP)


def _cfg_new(p: argparse.ArgumentParser) -> None:
    p.add_argument("commessa")
    p.add_argument("modello")
    p.add_argument("model_type", choices=create_project.ALGORITHMS)


def _cfg_train(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--no-evaluate", action="store_true",
                   help="Skip the automatic post-training evaluation.")


def _cfg_test(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--conf-thres", "--threshold", dest="conf_thres", type=float,
                   default=None, help="Confidence/threshold (0-1).")
    p.add_argument("--model-path", dest="model_file", default=None,
                   help="Checkpoint/model file; skips the interactive model selection.")
    p.add_argument("--input-size", nargs=2, type=int, metavar=("H", "W"),
                   default=None, help="Checkpoint input size (YOLO or semantic segmentation).")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None,
                   help="Inference device (default: automatic; anomaly detection is CPU only).")
    p.add_argument("--mode", choices=["pytorch", "onnx"], default=None,
                   help="Inference engine (segmentation only).")
    p.add_argument("--run", default=None,
                   help="Test a specific trained model under the project's models/ dir "
                        "(run name, e.g. cmp_rfdetr_nano or a substring like rfdetr_nano).")
    p.add_argument("--images", help="Directory of test images (overrides the project's test folder).")
    p.add_argument("--onnx-precision", choices=["fp16", "int8"], help="Select an exported ONNX precision.")
    p.add_argument("--onnx", dest="use_onnx", action="store_true",
                   help="Test the exported ONNX model instead of the base checkpoint.")
    p.add_argument("--openvino", dest="use_openvino", action="store_true",
                   help="Test the exported OpenVINO IR (.xml) instead of the base "
                        "checkpoint (classification / RF-DETR detection).")


def _cfg_commessa_only(p: argparse.ArgumentParser) -> None:
    p.add_argument("commessa", nargs="?")


def _cfg_evaluate(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--model-path", dest="model_file", default=None,
                   help="Checkpoint to evaluate (default: newest).")
    p.add_argument("--split", default=None, help="Labelled split (default: val).")
    p.add_argument("--run", default=None,
                   help="Evaluate a specific trained model under the project's models/ dir "
                        "(run name, e.g. cmp_rfdetr_nano or a substring like rfdetr_nano).")


def _cfg_remove_model(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--keep-data", action="store_true",
                   help="Only remove the ml_pipeline entry; keep dataset and artifacts.")
    p.add_argument("--yes", dest="assume_yes", action="store_true",
                   help="Skip the confirmation prompt (for scripts).")


def _cfg_compare(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--backends", dest="backends_arg", default=None,
                   help="Comma-separated model strings: any YOLO (yolo11n, yolov8s, "
                        "yolov5m, ...) and/or rfdetr_atto|femto|pico|nano|small|medium|large. "
                        "e.g. yolov5n,yolov8n,yolo11n,rfdetr_nano")
    p.add_argument("--epochs", type=int, default=None,
                   help=f"Shared epochs for a fair comparison (same for every "
                        f"backend; default: {DEFAULT_COMPARE_EPOCHS}).")


def _cfg_demo(p: argparse.ArgumentParser) -> None:
    p.add_argument("--task", choices=["detection", "segmentation"], default=None,
                   help="Object detection or instance segmentation (default: interactive).")
    p.add_argument("--backend", choices=["yolo", "rfdetr"], default=None,
                   help="Model family (default: interactive choice).")
    p.add_argument("--variant", default=None,
                   help=_DEMO_VARIANT_HELP)
    p.add_argument("--images", default=None, help="Directory of input images.")
    p.add_argument("--output", default=None, help="Output directory (default: artifacts/_demo/...).")
    p.add_argument("--conf", type=float, default=None, help="Confidence threshold (0-1).")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None,
                   help="Inference device (default: automatic).")
    p.add_argument("--input-size", nargs=2, type=int, metavar=("H", "W"),
                   help="YOLO pretrained inference size.")


def _cfg_ui(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--port", type=int, default=8501, help="Streamlit port (default: 8501).")
    p.add_argument("--run", default=None,
                   help="Use a specific trained run (name or substring, e.g. rfdetr_nano).")
    p.add_argument("--demo", action="store_true",
                   help="Demo mode: a COCO-pretrained model, no project/training.")
    p.add_argument("--backend", choices=["yolo", "rfdetr"], default=None,
                   help="Demo backend (with --demo).")
    p.add_argument("--variant", default=None,
                   help=_DEMO_VARIANT_HELP)
    p.add_argument("--task", choices=["detection", "segmentation"], default="detection",
                   help="Demo task (with --demo); default detection.")


def _cfg_convert_masks(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--out", default=None,
                   help="Output labels dir (default: <project>/dataset/labels).")
    p.add_argument("--class-values", dest="class_values", default=None,
                   help="Comma-separated mask pixel values -> classes 0,1,... "
                        "(multi-class). Default: binary (non-zero -> class 0).")
    p.add_argument("--min-area", dest="min_area", type=float, default=None,
                   help="Drop components smaller than this many pixels (default: 10).")
    p.add_argument("--epsilon", type=float, default=None,
                   help="Polygon simplification, fraction of perimeter (0 = off).")
    p.add_argument("--to-project", dest="to_project", default=None,
                   help="One-shot: scaffold a new instance-seg project with this "
                        "name, copy images and write labels into it (ready to train/compare).")
    p.add_argument("--type", dest="project_type", default=None,
                   choices=["yolo_segmentation", "rfdetr_segmentation"],
                   help="Type of the --to-project project (default: yolo_segmentation).")


COMMANDS: list[Command] = [
    Command("new", "Scaffold a new project", "1", "Create New Project",
            run=lambda a: cmd_new(a.commessa, a.modello, a.model_type),
            handler=cmd_new, configure=_cfg_new,
            menu_handler=_new_project_interactive),
    Command("preprocessing", "Launch the preprocessing tool", "2", "Image Preprocessing",
            run=lambda a: cmd_preprocessing(), handler=cmd_preprocessing),
    Command("train", "Train a model", "3", "Train",
            run=lambda a: cmd_train(a.commessa, a.modello, evaluate_after=not a.no_evaluate),
            handler=cmd_train, configure=_cfg_train),
    Command("test", "Run inference/testing", "4", "Test",
            run=lambda a: cmd_test(a.commessa, a.modello, conf_thres=a.conf_thres,
                                   model_file=a.model_file, input_size=a.input_size, mode=a.mode,
                                   run=a.run, use_onnx=a.use_onnx, use_openvino=a.use_openvino,
                                    onnx_precision=a.onnx_precision, images=a.images,
                                    device=a.device),
            handler=cmd_test, configure=_cfg_test),
    Command("labeling", "Launch a labeling tool", "5", "Data Labeling",
            run=lambda a: cmd_labeling(), handler=cmd_labeling),
    Command("export-onnx", "Export a model to ONNX", "6", "Export Model to ONNX",
            run=lambda a: cmd_export_onnx(a.commessa, a.modello, run=a.run,
                                          compact_cpu=a.compact_cpu,
                                          size_limit_bytes=a.size_limit_bytes, precision=a.precision,
                                          calibration_npz=a.calibration_npz, calibration_images=a.calibration_images),
            handler=cmd_export_onnx, menu_handler=_export_onnx_interactive, configure=_cfg_export_onnx),
    Command("export-openvino", "Export a model to OpenVINO + quantize", "7",
            "Export Model to OpenVINO",
            run=lambda a: cmd_export_openvino(a.commessa, a.modello, run=a.run,
                                              precision=a.precision,
                                              calibration_images=a.calibration_images),
            handler=cmd_export_openvino, menu_handler=_export_openvino_interactive,
            configure=_cfg_export_openvino),
    Command("dvc-save", "Version dataset changes with DVC", "8", "Save Data Changes (DVC)",
            run=lambda a: cmd_dvc_save(), handler=cmd_dvc_save),
    Command("export-dataset", "Export a YOLO dataset to COCO", "9", "Export Dataset to COCO",
            run=lambda a: cmd_export_dataset(a.commessa, a.modello),
            handler=cmd_export_dataset, configure=_add_commessa_modello),
    Command("evaluate", "Quantitative metrics on a labelled split", "10",
            "Evaluate Model (metrics)",
            run=lambda a: cmd_evaluate(a.commessa, a.modello, model_file=a.model_file,
                                       split=a.split, run=a.run),
            handler=cmd_evaluate, configure=_cfg_evaluate),
    Command("demo", "Run a COCO-pretrained model on a folder of images", "11",
            "Demo Pretrained Model (COCO)",
            run=lambda a: cmd_demo(images=a.images, backend=a.backend, variant=a.variant,
                                    output=a.output, conf=a.conf, task=a.task,
                                    device=a.device, input_size=a.input_size),
            handler=cmd_demo, menu_handler=_demo_interactive, configure=_cfg_demo),
    Command("compare", "Train and compare backends on the same dataset", "12",
            "Compare Backends (compare: trains sequentially, then compares)",
            run=lambda a: cmd_compare(a.commessa, a.modello, backends_arg=a.backends_arg,
                                      epochs=a.epochs),
            handler=cmd_compare, configure=_cfg_compare),
    Command("convert-masks",
            "Convert semantic-seg raster masks to YOLO-seg polygon labels", "13",
            "Masks -> YOLO-seg Polygons (convert-masks)",
            run=lambda a: cmd_convert_masks(a.commessa, a.modello, out=a.out,
                                            class_values=a.class_values, min_area=a.min_area,
                                            epsilon=a.epsilon, to_project=a.to_project,
                                            project_type=a.project_type),
            handler=cmd_convert_masks, configure=_cfg_convert_masks),
    Command("remove-model", "Remove a model from a project (ml_pipeline + files)", "14",
            "Remove Model from Project",
            run=lambda a: cmd_remove_model(a.commessa, a.modello,
                                           keep_data=a.keep_data, assume_yes=a.assume_yes),
            handler=cmd_remove_model, configure=_cfg_remove_model),
    Command("check-dataset", "Validate a project's dataset before training", "15",
            "Check Dataset (health check)",
            run=lambda a: cmd_check_dataset(a.commessa, a.modello),
            handler=cmd_check_dataset, configure=_add_commessa_modello),
    Command("ui", "Streamlit GUI: test a trained model or a COCO demo on an image", "16",
            "GUI: try a model on an image (Streamlit)",
            run=lambda a: cmd_ui(a.commessa, a.modello, port=a.port, run=a.run,
                                 demo=a.demo, backend=a.backend, variant=a.variant, task=a.task),
            handler=cmd_ui, configure=_cfg_ui),
    Command("info", "Show project paths and trained runs", "17", "Project Info",
            run=lambda a: cmd_info(a.commessa, a.modello),
            handler=cmd_info, configure=_add_commessa_modello),
]

COMMANDS_BY_NAME = {c.name: c for c in COMMANDS}
_MENU_COMMANDS = sorted(COMMANDS, key=lambda c: int(c.menu_key))
COMMANDS_BY_MENU = {c.menu_key: c for c in COMMANDS}


# ---------------------------------------------------------------------------
# Menu loop
# ---------------------------------------------------------------------------

def _render_menu() -> str:
    bar = "=" * 47
    lines = ["", bar, " Choose a task to run:", bar]
    lines += [f" {YELLOW}{c.menu_key}. {c.menu_label}{RESET}" for c in _MENU_COMMANDS]
    lines.append(f" {YELLOW}0. Exit{RESET}")
    lines.append(bar)
    return "\n".join(lines)


def menu_loop() -> None:
    max_key = max(int(c.menu_key) for c in COMMANDS)
    while True:
        _print_banner()
        print(_render_menu())
        try:
            choice = input(f"Enter the option number (0-{max_key}): ").strip()
        except EOFError:
            print("\nExiting.")
            return
        if choice == "0":
            print("Exiting.")
            return
        command = COMMANDS_BY_MENU.get(choice)
        if command is None:
            print("Invalid choice. Try again.")
            _pause()
            continue
        try:
            command.menu_run()
        except (KeyboardInterrupt, EOFError):
            print("\nOperation cancelled.")
        _pause()


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with one subparser per registered command."""
    parser = argparse.ArgumentParser(prog="vision", description="Vision CLI launcher.")
    sub = parser.add_subparsers(dest="command")
    for command in COMMANDS:
        command.configure(sub.add_parser(command.name, help=command.help))
    return parser


def main() -> int:
    if not cli_utils.check_uv():
        print("ERROR: 'uv' is not installed or not on PATH.\n"
              "Install uv from https://docs.astral.sh/uv/ and retry.", file=sys.stderr)
        return 1

    # Expose the orchestration env's Scripts dir (dvc, ...) on PATH for subprocesses.
    os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")

    args = build_parser().parse_args()
    command = COMMANDS_BY_NAME.get(args.command)
    if command is None:
        menu_loop()
    else:
        command.run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
