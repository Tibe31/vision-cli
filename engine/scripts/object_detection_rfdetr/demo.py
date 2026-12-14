"""RF-DETR COCO-pretrained demo (Roboflow ``rfdetr``).

Run a stock, COCO-pretrained RF-DETR model on any folder of images — no
project, no config, no training. Works for both object **detection**
(``RFDETR*`` variants, boxes) and instance **segmentation**
(``--task segmentation`` → ``RFDETRSeg*`` variants, masks). The pretrained
weights are auto-downloaded on first use and the annotated images carry the
real COCO class names, read directly from ``detections.data["class_name"]``
(RF-DETR resolves the sparse COCO ids for us).

Usage::

    python demo.py --images <folder> --output <folder> [--task detection]
                   [--variant nano] [--conf 0.3]
"""

import argparse
import sys
import time
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from object_detection_rfdetr.variants import VARIANT_ALIASES

# UTF-8 console (RF-DETR prints Unicode tables; cp1252 would crash).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff"}


def _print_inference_average(inference_times: list[float]) -> None:
    """Report steady-state latency after the first successful prediction."""
    measured = inference_times[1:]
    if measured:
        average = sum(measured) / len(measured)
        print(f"[INFO] Average inference: {average:.1f} ms/image over {len(measured)} images "
              "(first image excluded as warm-up).")
    elif inference_times:
        print("[INFO] Average inference: n/a (only the warm-up image was processed).")


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RF-DETR COCO-pretrained demo on a folder of images.")
    parser.add_argument("--images", required=True, help="Directory of input images.")
    parser.add_argument("--output", required=True, help="Directory for annotated results.")
    parser.add_argument("--variant", default="nano", choices=[name for name in VARIANT_ALIASES if "_" not in name],
                        help="RF-DETR size (auto-downloaded COCO weights); default nano.")
    parser.add_argument("--task", choices=["detection", "segmentation"], default="detection",
                        help="detection (boxes) or segmentation (masks); default detection.")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold (0-1).")
    parser.add_argument("--device", default=None, help="torch device (cuda/cpu); default: auto.")
    return parser


def main() -> int:
    parser = get_parser()
    args = parser.parse_args()
    key = f"seg_{args.variant}" if args.task == "segmentation" else args.variant
    if key not in VARIANT_ALIASES:
        parser.error(f"{args.variant} is only available for detection.")
    images_dir = Path(args.images)
    if not images_dir.is_dir():
        print(f"[ERROR] Images folder not found: {args.images}")
        return 1

    images = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        print(f"[ERROR] No image in {images_dir}.")
        return 1

    import cv2
    import rfdetr
    import supervision as sv
    import torch
    from PIL import Image

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] RF-DETR COCO-pretrained demo ({args.task}): {args.variant}")
    print(f"[INFO] Inference on {'GPU' if device != 'cpu' else 'CPU'} (device={device}).")

    model = getattr(rfdetr, VARIANT_ALIASES[key])(device=device)  # auto-downloads COCO weights
    use_cuda = torch.cuda.is_available() and str(device) != "cpu"

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_annotator = sv.MaskAnnotator()
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    inference_times = []
    for img_path in images:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"[WARN] Unreadable image, skipped: {img_path}")
            continue
        # Feed predict() an explicit 3-channel RGB image: passing the path lets
        # RF-DETR's loader keep an alpha channel (RGBA -> 4 channels), which
        # predict() rejects ("Tensor inputs must be ... 3 channels").
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        # Time just the inference. On CUDA, sync around it so the async kernels
        # are actually finished when we read the clock (otherwise it lies).
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        detections = model.predict(rgb, threshold=args.conf)
        if use_cuda:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000
        inference_times.append(elapsed_ms)
        # RF-DETR attaches the resolved COCO name to data["class_name"].
        names = detections.data.get("class_name") if detections.class_id is not None else None
        confidences = detections.confidence if detections.confidence is not None else []
        labels = [f"{n} {c:.2f}" for n, c in zip(names if names is not None else [], confidences)]
        annotated = image.copy()
        if args.task == "segmentation" and detections.mask is not None:
            annotated = mask_annotator.annotate(annotated, detections)
        annotated = box_annotator.annotate(annotated, detections)
        annotated = label_annotator.annotate(annotated, detections, labels)
        cv2.imwrite(str(out_dir / img_path.name), annotated)
        print(f"[INFO] {img_path.name}: {len(labels)} objects detected ({elapsed_ms:.1f} ms).")

    _print_inference_average(inference_times)
    print(f"[INFO] Demo complete. Annotated images (COCO class names) in: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
