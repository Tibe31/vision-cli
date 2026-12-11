"""Object-detection / segmentation training entry point (Ultralytics YOLO).

Thin wrapper around the Ultralytics ``YOLO`` API. A single code path drives
every YOLO generation — the model is chosen per project in ``config.yaml``::

    model: yolo11s        # detect  (v5/v8/v11/... just change this string)
    model: yolo11s-seg    # segment (Ultralytics infers the task from the name)

The wrapper reads the project's ``config.yaml``, performs the optional
auto-split (shared ``data_splitter``), writes a temporary Ultralytics
``data.yaml``, trains, and exports the best checkpoint to ONNX with the
project's performance metrics embedded as metadata.

Usage::

    python train.py <commessa> <modello>
"""

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import yaml

# Ensure the shared scripts/ directory is importable (config_paths, etc.).
scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

import pretrained_cache
from config_paths import PATHS, project_artifacts_path, project_config_path, training_models_path
from data_splitter import perform_auto_split
from onnx_utils import add_onnx_metadata

# Ultralytics auto-installs missing optional deps at runtime (e.g. onnxruntime-gpu
# during ONNX export when CUDA is present), which hangs offline / on a flaky
# network. Everything needed is already pinned in the env, so disable it. Must be
# set before importing ultralytics (AUTOINSTALL is read at import time).
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO  # noqa: E402

DEFAULT_MODEL = "yolo11s.pt"

# Hyperparameters from config.yaml are forwarded to ``YOLO.train`` only if the
# key is a recognised Ultralytics training argument. Legacy YOLOv5-only keys
# (obj, obj_pw, cls_pw, iou_t, anchor_t, fl_gamma, anchors, ...) are dropped.
ULTRALYTICS_HYP_KEYS = {
    "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs",
    "warmup_momentum", "warmup_bias_lr", "box", "cls", "dfl", "pose", "kobj",
    "label_smoothing", "nbs", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate",
    "scale", "shear", "perspective", "flipud", "fliplr", "bgr", "mosaic",
    "mixup", "copy_paste", "close_mosaic", "cos_lr", "optimizer",
}


def get_parser() -> argparse.ArgumentParser:
    """Return the CLI argument parser."""
    parser = argparse.ArgumentParser(description="Train a YOLO model (Ultralytics).")
    parser.add_argument("commessa", help="Project number (e.g. 1230)")
    parser.add_argument("modello", help="Station/model name (e.g. st1)")
    parser.add_argument("--device", default=None, help="cuda device, e.g. 0 or cpu")
    return parser


def _resolve_dataset(config: dict, commessa: str, modello: str) -> dict:
    """Resolve train/val/test image directories and build an Ultralytics data dict.

    Honours ``auto_split`` (delegated to the shared ``data_splitter``); otherwise
    falls back to the standard ``dataset/<split>/images`` layout.
    """
    dataset_root = Path(PATHS["data"]) / commessa / modello / "dataset"
    train_dir = config.get(PATHS["training_conf_key"], "train")
    val_dir = config.get(PATHS["validation_conf_key"], "val")
    test_dir = config.get(PATHS["testing_conf_key"])

    if config.get("auto_split", {}).get("enabled"):
        split_args = SimpleNamespace(project_number=commessa, station_number=modello)
        train_dir, val_dir, test_dir = perform_auto_split(config, split_args)
    else:
        train_dir = str(dataset_root / train_dir / "images")
        val_dir = str(dataset_root / val_dir / "images")
        test_dir = str(dataset_root / test_dir / "images") if test_dir else None

    names = config.get("names", {0: "oggetto"})
    data = {
        "path": "",
        "train": str(train_dir),
        "val": str(val_dir),
        "names": names,
    }
    if test_dir:
        data["test"] = str(test_dir)
    return data


def _write_data_yaml(data: dict, dest_dir: Path) -> Path:
    """Write the Ultralytics data dict to a temporary data.yaml and return its path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix="_data.yaml", dir=str(dest_dir))
    os.close(fd)
    with open(tmp, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)
    return Path(tmp)


def _export_onnx(best_pt: Path, config: dict, imgsz, metrics: dict,
                 artifacts_root: Path, run_name: str) -> None:
    """Export the best checkpoint to ONNX and embed performance metadata."""
    print("\n--- Starting ONNX conversion ---")
    onnx_dir = artifacts_root / "onnx_models"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    final_onnx = onnx_dir / f"{run_name}_best.onnx"

    exported = YOLO(str(best_pt)).export(format="onnx", opset=12, imgsz=imgsz)
    exported = Path(exported)
    if not exported.exists():
        print(f"[WARN] ONNX not found after export ({exported}).")
        return

    shutil.move(str(exported), str(final_onnx))
    print(f"ONNX conversion complete: {final_onnx}")

    meta = {k: f"{v:.4f}" for k, v in metrics.items() if isinstance(v, (int, float))}
    if meta and add_onnx_metadata(str(final_onnx), meta):
        print(f"Metadata added: {meta}")


def train(args: argparse.Namespace) -> None:
    """Train an object-detection / segmentation model."""
    cfg_path = project_config_path(args.commessa, args.modello)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {cfg_path}")
    with open(cfg_path) as f:
        config = yaml.safe_load(f) or {}

    model_name = config.get("model") or config.get("weights") or DEFAULT_MODEL
    # Ultralytics resolves bare stems for most families, but legacy YOLOv5 names
    # (e.g. "yolov5n") only download when given the ".pt" suffix — which also
    # triggers the yolov5n -> yolov5nu remap. Appending ".pt" to any
    # extensionless model name is harmless ("yolo11s" -> "yolo11s.pt" works too)
    # and fixes the legacy names; explicit ".yaml"/".pt"/paths are left as-is.
    if model_name and not Path(model_name).suffix:
        model_name += ".pt"
    imgsz = config.get("imgsz", config.get("img", 640))
    artifacts_root = project_artifacts_path(args.commessa, args.modello)
    run_name = config.get("run_name", f"{args.commessa}_{args.modello}")
    output_dir = training_models_path(artifacts_root, run_name)

    data = _resolve_dataset(config, args.commessa, args.modello)
    data_yaml = _write_data_yaml(data, artifacts_root / "models")

    hyp = config.get("hyperparameters", {}) or {}
    hyp_kwargs = {k: v for k, v in hyp.items() if k in ULTRALYTICS_HYP_KEYS}

    train_kwargs = dict(
        data=str(data_yaml),
        epochs=config.get("epochs", 100),
        imgsz=imgsz,
        batch=config.get("batch", 16),
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
        **hyp_kwargs,
    )
    if config.get("patience") is not None:
        train_kwargs["patience"] = config["patience"]

    # Custom augmentation pipeline: Ultralytics' albumentations step is hard-coded,
    # so the `albumentations:` config section only takes effect once the class is
    # swapped (see albumentations_patch). Errors here are fatal on purpose — a
    # silently ignored augmentation config is exactly what this replaces.
    if config.get("albumentations"):
        from albumentations_patch import apply as apply_albumentations
        applied = apply_albumentations(
            config["albumentations"], segmentation="-seg" in str(model_name).lower())
        print(f"[SUMMARY] Custom albumentations: {applied}")
    if args.device is not None:
        train_kwargs["device"] = args.device

    print(f"[SUMMARY] Model: {model_name} | imgsz: {imgsz} | "
          f"epochs: {train_kwargs['epochs']} | batch: {train_kwargs['batch']}")

    try:
        # Load inside the shared cache dir so any auto-download lands there (and
        # is reused next time) instead of the repo root; then train from the
        # original working directory.
        with pretrained_cache.cache_cwd():
            model = YOLO(model_name)
        results = model.train(**train_kwargs)
    finally:
        # The temporary data.yaml is no longer needed once training has started.
        try:
            data_yaml.unlink()
        except OSError:
            pass

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        print(f"[WARN] 'best.pt' not found at {best_pt}. Skipping ONNX export.")
        return

    metrics = getattr(results, "results_dict", {}) or {}
    onnx_metrics = {
        "mAP50": metrics.get("metrics/mAP50(B)"),
        "mAP50-95": metrics.get("metrics/mAP50-95(B)"),
        "precision": metrics.get("metrics/precision(B)"),
        "recall": metrics.get("metrics/recall(B)"),
    }
    try:
        _export_onnx(best_pt, config, imgsz, onnx_metrics, artifacts_root, run_name)
    except Exception as exc:  # noqa: BLE001
        print(f"--- Unexpected error during ONNX export: {exc} ---")


if __name__ == "__main__":
    train(get_parser().parse_args())
