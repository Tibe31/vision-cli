"""YOLO COCO-pretrained demo (Ultralytics).

Run a stock, COCO-pretrained YOLO model on any folder of images — no project,
no config, no training. For quickly trying object detection: the pretrained
weights are auto-downloaded on first use and the annotated images carry the
real COCO class names (person, car, dog, ...).

Usage::

    python demo.py --images <folder> --output <folder> [--variant yolo11n] [--conf 0.25]
"""

import argparse
import os
import sys
from pathlib import Path

# No runtime auto-install (see train.py); everything needed is pinned.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO  # noqa: E402


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLO COCO-pretrained demo on a folder of images.")
    parser.add_argument("--images", required=True, help="Directory of input images.")
    parser.add_argument("--output", required=True, help="Directory for annotated results.")
    parser.add_argument("--variant", default="yolo11n",
                        help="YOLO model (auto-downloaded): yolo11n/s/m, yolov8n, ... (default yolo11n).")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (0-1).")
    parser.add_argument("--device", default=None, help="cuda device (e.g. 0) or cpu; default: auto.")
    return parser


def main() -> int:
    args = get_parser().parse_args()
    if not Path(args.images).is_dir():
        print(f"[ERRORE] Cartella immagini non trovata: {args.images}")
        return 1

    model_name = args.variant if args.variant.endswith(".pt") else f"{args.variant}.pt"

    import torch
    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Demo YOLO COCO-pretrained: {model_name}")
    print(f"[INFO] Inferenza su {'GPU' if device != 'cpu' else 'CPU'} (device={device}).")

    out = Path(args.output)
    os.makedirs(out, exist_ok=True)
    model = YOLO(model_name)  # auto-downloads the COCO-pretrained weights
    model.predict(
        source=args.images, conf=args.conf, device=device,
        project=str(out.parent), name=out.name, exist_ok=True,
        save=True, save_txt=True,
    )
    print(f"[INFO] Demo completata. Immagini annotate (nomi classe COCO) in: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
