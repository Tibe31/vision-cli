"""Export a YOLO-labelled dataset to COCO format (``export-dataset`` CLI action).

Standalone deliverable: converts a project's YOLO dataset
(``data/<commessa>/<modello>/dataset/{images,labels}``) into a flat COCO folder
(images + ``_annotations.coco.json``) that can be shared or imported into
Roboflow / RF-DETR / other COCO tooling. Reuses the same ``supervision``-based
converter the RF-DETR training path uses, so the labelled YOLO data stays the
single source of truth.

Runs in the ``object_detection_rfdetr`` env (which provides ``supervision``).

Usage::

    python export_dataset.py <commessa> <modello> [--format coco] [--out <dir>]
"""

import argparse
import os
import sys
from pathlib import Path

import yaml

# Ensure the shared scripts/ directory is importable (config_paths, etc.).
scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import PATHS

from object_detection_rfdetr.yolo_coco import export_coco


def get_parser() -> argparse.ArgumentParser:
    """Return the CLI argument parser."""
    parser = argparse.ArgumentParser(description="Export a YOLO dataset to COCO.")
    parser.add_argument("commessa", help="Project number (e.g. 1230)")
    parser.add_argument("modello", help="Station/model name (e.g. st1)")
    parser.add_argument("--format", default="coco", choices=["coco"],
                        help="Output format (only 'coco' for now).")
    parser.add_argument("--out", default=None, help="Output directory.")
    return parser


def main(args: argparse.Namespace) -> None:
    """Convert a project's YOLO dataset to COCO."""
    project_root = Path(PATHS["data"]) / args.commessa / args.modello
    dataset_root = project_root / "dataset"
    images_dir = dataset_root / "images"
    labels_dir = dataset_root / "labels"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Cartella immagini non trovata: {images_dir}")

    names = {0: "oggetto"}
    cfg_path = project_root / "config.yaml"
    if cfg_path.exists():
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f) or {}
        names = cfg.get("names", names) or names

    out_dir = Path(args.out) if args.out else project_root / "coco_export"

    print(f"[EXPORT] {images_dir}  ->  {out_dir}  (formato: {args.format})")
    out_dir, n_images = export_coco(images_dir, labels_dir, names, out_dir)
    print(f"[EXPORT] Completato: {n_images} immagini + _annotations.coco.json in:\n  {out_dir}")


if __name__ == "__main__":
    main(get_parser().parse_args())
