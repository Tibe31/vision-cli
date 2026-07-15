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

# UTF-8 console (RF-DETR prints Unicode tables; cp1252 would crash).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff"}


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RF-DETR COCO-pretrained demo on a folder of images.")
    parser.add_argument("--images", required=True, help="Directory of input images.")
    parser.add_argument("--output", required=True, help="Directory for annotated results.")
    parser.add_argument("--variant", default="nano", choices=["nano", "small", "medium", "large"],
                        help="RF-DETR size (auto-downloaded COCO weights); default nano.")
    parser.add_argument("--task", choices=["detection", "segmentation"], default="detection",
                        help="detection (boxes) or segmentation (masks); default detection.")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold (0-1).")
    parser.add_argument("--device", default=None, help="torch device (cuda/cpu); default: auto.")
    return parser


def main() -> int:
    args = get_parser().parse_args()
    images_dir = Path(args.images)
    if not images_dir.is_dir():
        print(f"[ERRORE] Cartella immagini non trovata: {args.images}")
        return 1

    images = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        print(f"[ERRORE] Nessuna immagine in {images_dir}.")
        return 1

    import cv2
    import supervision as sv
    import torch
    from PIL import Image
    from rfdetr import (
        RFDETRLarge,
        RFDETRMedium,
        RFDETRNano,
        RFDETRSegLarge,
        RFDETRSegMedium,
        RFDETRSegNano,
        RFDETRSegSmall,
        RFDETRSmall,
    )

    detection_variants = {"nano": RFDETRNano, "small": RFDETRSmall,
                          "medium": RFDETRMedium, "large": RFDETRLarge}
    segmentation_variants = {"nano": RFDETRSegNano, "small": RFDETRSegSmall,
                             "medium": RFDETRSegMedium, "large": RFDETRSegLarge}
    variants = segmentation_variants if args.task == "segmentation" else detection_variants
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Demo RF-DETR COCO-pretrained ({args.task}): {args.variant}")
    print(f"[INFO] Inferenza su {'GPU' if device != 'cpu' else 'CPU'} (device={device}).")

    model = variants[args.variant](device=device)  # auto-downloads COCO weights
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
            print(f"[WARN] Immagine illeggibile, saltata: {img_path}")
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
        print(f"[INFO] {img_path.name}: {len(labels)} oggetti rilevati ({elapsed_ms:.1f} ms).")

    if inference_times:
        avg = sum(inference_times) / len(inference_times)
        print(f"[INFO] Inferenza media: {avg:.1f} ms/immagine su {len(inference_times)} immagini "
              f"(la prima include il warm-up).")
    print(f"[INFO] Demo completata. Immagini annotate (nomi classe COCO) in: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
