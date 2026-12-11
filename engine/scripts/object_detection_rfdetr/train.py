"""RF-DETR object-detection training entry point (Roboflow ``rfdetr``).

Alternative backend to the Ultralytics YOLO wrapper. RF-DETR is a transformer
(DETR) detector: it trains on COCO-format data, whereas the rest of vision-cli
labels in YOLO format. This wrapper therefore reads the project's
``config.yaml``, performs the shared ``data_splitter`` auto-split, converts the
YOLO splits to the RF-DETR (roboflow) COCO layout (``yolo_coco``), trains the
chosen variant on the GPU, and exports the best checkpoint to ONNX.

The model variant is chosen per project in ``config.yaml``::

    model: rfdetr_small     # rfdetr_nano | rfdetr_small | rfdetr_medium | rfdetr_large

Usage::

    python train.py <commessa> <modello>
"""

import argparse
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

# RF-DETR prints Unicode metric tables during validation; force UTF-8 on the
# console streams so the default Windows codepage (cp1252) does not crash the
# run with UnicodeEncodeError. Done before importing rfdetr so its loggers pick
# up the reconfigured streams.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# Ensure the shared scripts/ directory is importable (config_paths, etc.).
scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import (
    PATHS,
    dataset_view_dir,
    project_artifacts_path,
    project_config_path,
    training_models_path,
)
from data_splitter import perform_auto_split
from onnx_utils import add_onnx_metadata

from object_detection_rfdetr.yolo_coco import (
    VARIANT_ALIASES,
    build_coco_dataset,
    resolve_variant_class_name,
)

DEFAULT_VARIANT = "rfdetr_small"


def get_parser() -> argparse.ArgumentParser:
    """Return the CLI argument parser."""
    parser = argparse.ArgumentParser(description="Train an RF-DETR model (Roboflow rfdetr).")
    parser.add_argument("commessa", help="Project number (e.g. 1230)")
    parser.add_argument("modello", help="Station/model name (e.g. st1)")
    parser.add_argument("--device", default=None, help="torch device, e.g. cuda, cuda:0 or cpu")
    return parser


def _resolve_variant(model_name: str):
    """Map a config ``model`` string to an RF-DETR variant class (import lazily).

    Handles both detection (``rfdetr_nano`` -> RFDETRNano) and instance
    segmentation (``rfdetr_seg_nano`` -> RFDETRSegNano) variants.
    """
    import rfdetr

    if str(model_name).strip().lower() not in VARIANT_ALIASES:
        print(f"[WARN] Variant '{model_name}' not recognised; using the default '{DEFAULT_VARIANT}'. "
              f"Valid values: {sorted(VARIANT_ALIASES)}")
    return getattr(rfdetr, resolve_variant_class_name(model_name, DEFAULT_VARIANT))


def _resolve_splits(config: dict, commessa: str, modello: str) -> dict:
    """Resolve per-split ``(images_dir, labels_dir)`` pairs for the COCO converter.

    Honours ``auto_split`` (delegated to the shared ``data_splitter``, which
    returns the ``images`` dirs — the sibling ``labels`` dir is derived).
    Otherwise falls back to the standard ``dataset/<split>/{images,labels}``.
    Keys use RF-DETR's split names (``train``/``valid``/``test``).
    """
    def with_labels(images_dir):
        if not images_dir:
            return (None, None)
        images_dir = Path(images_dir)
        return (str(images_dir), str(images_dir.parent / "labels"))

    if config.get("auto_split", {}).get("enabled"):
        split_args = SimpleNamespace(project_number=commessa, station_number=modello)
        train_img, val_img, test_img = perform_auto_split(config, split_args)
        return {
            "train": with_labels(train_img),
            "valid": with_labels(val_img),
            "test": with_labels(test_img),
        }

    dataset_root = Path(PATHS["data"]) / commessa / modello / "dataset"
    train_dir = config.get(PATHS["training_conf_key"], "train")
    val_dir = config.get(PATHS["validation_conf_key"], "val")
    test_dir = config.get(PATHS["testing_conf_key"])
    splits = {
        "train": with_labels(dataset_root / train_dir / "images"),
        "valid": with_labels(dataset_root / val_dir / "images"),
    }
    if test_dir:
        splits["test"] = with_labels(dataset_root / test_dir / "images")
    return splits


def _export_onnx(model, config: dict, artifacts_root: Path, run_name: str) -> None:
    """Export the trained RF-DETR model to ONNX and embed basic metadata."""
    print("\n--- Starting ONNX conversion ---")
    onnx_dir = artifacts_root / "onnx_models"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    export_dir = onnx_dir / f"{run_name}_export"
    # verbose=False: don't dump the whole ONNX graph to stdout (hundreds of
    # illegible lines) — it also sets torch.onnx/export logging to "error".
    model.export(output_dir=str(export_dir), opset_version=17, verbose=False)

    produced = sorted(export_dir.glob("*.onnx"))
    if not produced:
        print(f"[WARN] ONNX not found after export ({export_dir}).")
        return
    final_onnx = onnx_dir / f"{run_name}_best.onnx"
    shutil.move(str(produced[0]), str(final_onnx))
    # Drop the now-empty export scratch dir.
    shutil.rmtree(export_dir, ignore_errors=True)
    print(f"ONNX conversion complete: {final_onnx}")

    meta = {
        "model": str(config.get("model", DEFAULT_VARIANT)),
        "resolution": str(config.get("resolution", "")),
        "num_classes": str(len(config.get("names", {0: "oggetto"}))),
    }
    meta = {k: v for k, v in meta.items() if v}
    if meta and add_onnx_metadata(str(final_onnx), meta):
        print(f"Metadata added: {meta}")


def train(args: argparse.Namespace) -> None:
    """Train an RF-DETR object-detection model."""
    cfg_path = project_config_path(args.commessa, args.modello)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found at: {cfg_path}")
    with open(cfg_path) as f:
        config = yaml.safe_load(f) or {}

    model_name = config.get("model", DEFAULT_VARIANT)
    names = config.get("names", {0: "oggetto"})
    artifacts_root = project_artifacts_path(args.commessa, args.modello)
    run_name = config.get("run_name", f"{args.commessa}_{args.modello}")
    output_dir = training_models_path(artifacts_root, run_name)

    # Build the COCO dataset (roboflow layout) from the project's YOLO splits.
    splits = _resolve_splits(config, args.commessa, args.modello)
    project = Path(PATHS["data"]) / args.commessa / args.modello
    view = dataset_view_dir(project, artifacts_root) if os.getenv("VISION_RUN_DIR") else project
    coco_root = view / "_rfdetr_coco"
    build_coco_dataset(splits, names, coco_root)

    train_kwargs = dict(
        dataset_dir=str(coco_root),
        output_dir=str(output_dir),
        epochs=int(config.get("epochs", 100)),
        batch_size=int(config.get("batch_size", 4)),
        grad_accum_steps=int(config.get("grad_accum_steps", 4)),
        lr=float(config.get("lr", 1e-4)),
    )
    # `patience` is the shared early-stopping knob across every backend: setting
    # it here is enough to turn RF-DETR's early stopping on (the explicit
    # `early_stopping` flag still works on its own, with RF-DETR's own default).
    patience = config.get("patience")
    patience = int(patience) if patience else 0
    train_kwargs["early_stopping"] = bool(config.get("early_stopping", False)) or bool(patience)
    if patience:
        train_kwargs["early_stopping_patience"] = patience
    if train_kwargs["early_stopping"]:
        print(f"[SUMMARY] Early stopping: patience {patience or 'default'} epochs")
    if config.get("resolution") is not None:
        train_kwargs["resolution"] = int(config["resolution"])
    device = args.device or ("cuda" if _cuda_available() else "cpu")
    train_kwargs["device"] = device

    print(f"[SUMMARY] Model: {model_name} | device: {device} | "
          f"epochs: {train_kwargs['epochs']} | batch: {train_kwargs['batch_size']} | "
          f"classes: {len(names)}")

    variant_cls = _resolve_variant(model_name)
    model = variant_cls()
    model.train(**train_kwargs)

    best_pt = output_dir / "checkpoint_best_total.pth"
    if not best_pt.exists():
        print(f"[WARN] '{best_pt.name}' not found in {output_dir}. Skipping ONNX export.")
        return
    print(f"Best checkpoint: {best_pt}")

    try:
        _export_onnx(model, config, artifacts_root, run_name)
    except Exception as exc:  # noqa: BLE001
        print(f"--- Unexpected error during ONNX export: {exc} ---")


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    train(get_parser().parse_args())
