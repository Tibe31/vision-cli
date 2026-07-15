"""Object-detection / segmentation inference entry point (Ultralytics YOLO).

Thin wrapper around ``YOLO.predict``. Interactively selects a trained ``.pt``
checkpoint, runs inference on a folder of images, and saves annotated images
plus YOLO-format ``.txt`` labels to the output directory.

Usage::

    python test.py <commessa> <modello> <images_path> <outputs_path> <model_dir> [--conf-thres 0.25]
"""

import argparse
import os
import sys
from pathlib import Path

import yaml

# Ensure the shared scripts/ directory is importable (config_paths, shared_utils).
scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import PATHS
from shared_utils import select_model_interactively

# Disable Ultralytics' runtime auto-install (hangs offline / on flaky networks);
# the env already pins everything needed. Must precede the ultralytics import.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO  # noqa: E402


def get_parser() -> argparse.ArgumentParser:
    """Return the CLI argument parser."""
    parser = argparse.ArgumentParser(description="YOLO inference (Ultralytics).")
    parser.add_argument("commessa", help="Project number (e.g. 1230)")
    parser.add_argument("modello", help="Station/model name (e.g. st1)")
    parser.add_argument("images_path", help="Directory of test images.")
    parser.add_argument("outputs_path", help="Output directory for results.")
    parser.add_argument("model_dir", help="Directory containing the trained checkpoint(s).")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="Confidence threshold (0-1).")
    parser.add_argument("--device", default=None, help="cuda device, e.g. 0 or cpu")
    parser.add_argument("--model-path", default=None,
                        help="Checkpoint (.pt) to use; skips the interactive selection.")
    return parser


def _imgsz_from_config(commessa: str, modello: str):
    """Read the inference image size from the project config.yaml, if present."""
    cfg_path = Path(PATHS["data"]) / commessa / modello / "config.yaml"
    if not cfg_path.exists():
        return None
    try:
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return None
    imgsz = cfg.get("imgsz", cfg.get("img"))
    if isinstance(imgsz, (list, tuple)):
        return [int(x) for x in imgsz]
    return int(imgsz) if imgsz is not None else None


def test(args: argparse.Namespace) -> None:
    """Run YOLO inference on a folder of images."""
    if args.model_path:  # non-interactive: explicit checkpoint from the CLI
        if not os.path.exists(args.model_path):
            print(f"[ERRORE] Checkpoint non trovato: {args.model_path}")
            return
        weights = args.model_path
    else:
        weights = select_model_interactively(args.model_dir, file_extension=".pt")
    if not weights:
        return
    print(f"[INFO] Caricamento modello da: {weights}")

    # Ultralytics saves to <project>/<name>; map that onto outputs_path itself
    # (parent + basename) so results land directly in outputs_path, matching
    # the previous pipeline contract instead of an extra "predict/" subfolder.
    out = Path(args.outputs_path)
    predict_kwargs = dict(
        source=args.images_path,
        conf=args.conf_thres,
        project=str(out.parent),
        name=out.name,
        exist_ok=True,
        save=True,
        save_txt=True,
    )
    imgsz = _imgsz_from_config(args.commessa, args.modello)
    if imgsz is not None:
        predict_kwargs["imgsz"] = imgsz
    # Resolve the device explicitly (Ultralytics would auto-select) so the
    # actual compute device is visible instead of silently chosen.
    import torch
    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu")
    predict_kwargs["device"] = device
    on_gpu = device != "cpu"
    print(f"[INFO] Inferenza su {'GPU' if on_gpu else 'CPU'} (device={device}).")

    os.makedirs(args.outputs_path, exist_ok=True)
    model = YOLO(weights)
    model.predict(**predict_kwargs)
    print(f"[INFO] Test completato. Risultati salvati in: {args.outputs_path}")


if __name__ == "__main__":
    test(get_parser().parse_args())
