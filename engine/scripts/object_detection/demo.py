"""YOLO COCO-pretrained demo (Ultralytics).

Run a stock, COCO-pretrained YOLO model on any folder of images — no project,
no config, no training. Works for both object **detection** and instance
**segmentation** (``--task segmentation`` uses a ``-seg`` model, and
Ultralytics draws the masks). The pretrained weights are auto-downloaded on
first use and the annotated images carry the real COCO class names.

Usage::

    python demo.py --images <folder> --output <folder> [--task detection]
                   [--variant yolo11n] [--conf 0.25]
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure the shared scripts/ directory is importable (pretrained_cache).
scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

import pretrained_cache  # noqa: E402

# No runtime auto-install (see train.py); everything needed is pinned.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO  # noqa: E402


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLO COCO-pretrained demo on a folder of images.")
    parser.add_argument("--images", required=True, help="Directory of input images.")
    parser.add_argument("--output", required=True, help="Directory for annotated results.")
    parser.add_argument("--variant", default="yolo11n",
                        help="YOLO model (auto-downloaded): yolo11n/s/m, yolov8n, ... (default yolo11n).")
    parser.add_argument("--task", choices=["detection", "segmentation"], default="detection",
                        help="detection (boxes) or segmentation (masks); default detection.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (0-1).")
    parser.add_argument("--device", default=None, help="cuda device (e.g. 0) or cpu; default: auto.")
    parser.add_argument("--input-size", nargs=2, type=int, metavar=("H", "W"),
                        help="Override inference input size (height width).")
    return parser


def main() -> int:
    args = get_parser().parse_args()
    if not Path(args.images).is_dir():
        print(f"[ERROR] Images folder not found: {args.images}")
        return 1

    # Segmentation uses a "-seg" model; Ultralytics infers the task and draws masks.
    variant = args.variant
    if args.task == "segmentation" and "-seg" not in variant:
        variant = f"{variant}-seg"
    model_name = variant if variant.endswith(".pt") else f"{variant}.pt"

    import torch
    device = args.device if args.device not in (None, "auto") else (0 if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda"):
        device = 0
    print(f"[INFO] YOLO COCO-pretrained demo ({args.task}): {model_name}")
    print(f"[INFO] Inference on {'GPU' if device != 'cpu' else 'CPU'} (device={device}).")

    out = Path(args.output)
    os.makedirs(out, exist_ok=True)
    # Load inside the shared cache dir so the COCO weights download there (and are
    # reused) instead of the current working directory.
    with pretrained_cache.cache_cwd():
        model = YOLO(model_name)  # auto-downloads the COCO-pretrained weights
    options = dict(source=args.images, conf=args.conf, device=device,
                   project=str(out.parent), name=out.name, exist_ok=True,
                   save=True, save_txt=True)
    if args.input_size:
        options["imgsz"] = args.input_size
    model.predict(**options)
    print(f"[INFO] Demo complete. Annotated images (COCO class names) in: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
