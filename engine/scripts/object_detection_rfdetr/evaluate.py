"""RF-DETR quantitative evaluation (supervision MeanAveragePrecision).

Measures a trained RF-DETR checkpoint on a labelled YOLO split
(``images``+``labels``): ground-truth boxes are read from the YOLO ``.txt``
labels, predictions come from ``RFDETR.predict`` at a very low threshold (mAP
needs the full ranked list of detections), and supervision's
``MeanAveragePrecision`` produces mAP50 / mAP75 / mAP50-95. Results are
printed and saved to ``artifacts/<commessa>/<modello>/metrics/metrics.json``.

Non-interactive by design: with no ``--model-path`` the newest
``checkpoint_best_total.pth`` is used.

Usage::

    python evaluate.py <commessa> <modello> [--split val] [--model-path P] [--device cpu]
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

# Quieten RF-DETR's evaluation noise before it is imported: its logger reads
# LOG_LEVEL at setup (so this must be set first), and the deprecation
# FutureWarnings fire at import time. This silences the informational WARNING
# logs (DINOv2 backbone not loaded — expected when finetuning — and "not
# optimized for inference"). We deliberately do NOT call optimize_for_inference:
# it would run RF-DETR in FP16 while Ultralytics YOLO is timed in FP32, making
# the `compare` latency apples-to-oranges. This script reports its own metrics
# table; real errors still surface (level ERROR). A user override is respected.
os.environ.setdefault("LOG_LEVEL", "ERROR")
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np

# UTF-8 console (RF-DETR prints Unicode tables; cp1252 would crash).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import yaml
from config_paths import PATHS, project_artifacts_path, project_config_path
from eval_utils import newest_file, resolve_split_dir, save_report

from object_detection_rfdetr.yolo_coco import is_segmentation

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff"}
# mAP integrates precision/recall over the full ranked detection list, so
# predictions are taken at a near-zero confidence threshold.
PREDICT_THRESHOLD = 0.001


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate an RF-DETR checkpoint (mAP).")
    parser.add_argument("commessa", help="Project number (e.g. 1230)")
    parser.add_argument("modello", help="Station/model name (e.g. st1)")
    parser.add_argument("--split", default="val", help="Labelled split to evaluate (default: val)")
    parser.add_argument("--model-path", default=None,
                        help="Checkpoint (.pth); default: newest checkpoint_best_total.pth.")
    parser.add_argument("--device", default=None, help="torch device, e.g. cuda or cpu")
    return parser


def _gt_detections(label_path: Path, width: int, height: int):
    """Build ground-truth sv.Detections from a YOLO label file (may be missing)."""
    import supervision as sv

    if not label_path.exists():
        return sv.Detections.empty()
    xyxy, class_ids = [], []
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls, cx, cy, bw, bh = (float(p) for p in parts[:5])
            xyxy.append([(cx - bw / 2) * width, (cy - bh / 2) * height,
                         (cx + bw / 2) * width, (cy + bh / 2) * height])
            class_ids.append(int(cls))
    if not xyxy:
        return sv.Detections.empty()
    return sv.Detections(xyxy=np.array(xyxy, dtype=np.float32),
                         class_id=np.array(class_ids, dtype=int))


def _gt_detections_seg(label_path: Path, width: int, height: int):
    """Build ground-truth sv.Detections with masks from a YOLO-seg polygon file.

    Each line is ``<class> x1 y1 x2 y2 ...`` (normalised polygon). The polygon is
    rasterised to a boolean mask; the bounding box is derived from its extent
    (sv.Detections requires ``xyxy``).
    """
    import cv2
    import supervision as sv

    if not label_path.exists():
        return sv.Detections.empty()
    masks, xyxy, class_ids = [], [], []
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 7:  # class + >= 3 points (6 coords)
                continue
            cls = int(float(parts[0]))
            coords = [float(v) for v in parts[1:]]
            pts = np.array(
                [(coords[i] * width, coords[i + 1] * height)
                 for i in range(0, len(coords) - 1, 2)],
                dtype=np.int32,
            )
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 1)
            masks.append(mask.astype(bool))
            xyxy.append([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()])
            class_ids.append(cls)
    if not masks:
        return sv.Detections.empty()
    return sv.Detections(
        xyxy=np.array(xyxy, dtype=np.float32),
        mask=np.array(masks),
        class_id=np.array(class_ids, dtype=int),
    )


def main() -> int:
    args = get_parser().parse_args()
    data_root = Path(PATHS["data"]) / args.commessa / args.modello
    artifacts_root = project_artifacts_path(args.commessa, args.modello)

    candidates = [artifacts_root / "tmp_split" / args.split] if os.getenv("VISION_RUN_DIR") else [
        data_root / "tmp_split" / args.split,
        data_root / "dataset" / args.split,
    ]
    split_dir = resolve_split_dir(candidates)
    if split_dir is None or not (split_dir / "images").is_dir():
        print(f"[ERROR] No labelled split '{args.split}' with images/labels found "
              f"(looked in tmp_split and dataset). Run a training with auto_split first.")
        return 1

    weights = args.model_path or newest_file(
        artifacts_root / "models", ["**/checkpoint_best_total.pth", "**/*.pth"]
    )
    if not weights or not os.path.exists(weights):
        print("[ERROR] No .pth checkpoint found: train the model or pass --model-path.")
        return 1

    cfg_path = project_config_path(args.commessa, args.modello)
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    seg = is_segmentation((config or {}).get("model", ""))
    task = "rfdetr_segmentation" if seg else "object_detection_rfdetr"
    print(f"[INFO] Task: {task}\n[INFO] Checkpoint: {weights}\n[INFO] Split: {split_dir}")

    import supervision as sv
    import torch
    from PIL import Image
    from rfdetr import RFDETR
    from supervision.metrics import MeanAveragePrecision, MetricTarget

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = RFDETR.from_checkpoint(weights, device=device)

    images = sorted(
        p for p in (split_dir / "images").iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        print(f"[ERROR] No image in {split_dir / 'images'}.")
        return 1

    import time

    # mAP is computed on masks for segmentation, on boxes for detection.
    target = MetricTarget.MASKS if seg else MetricTarget.BOXES
    map_metric = MeanAveragePrecision(metric_target=target)
    use_cuda = torch.cuda.is_available() and str(device) != "cpu"
    inference_times = []
    for img_path in images:
        # 3-channel RGB (a path could load as RGBA/4-channel and predict() rejects it).
        with Image.open(img_path) as im:
            width, height = im.size
            rgb = im.convert("RGB")
        label_file = split_dir / "labels" / f"{img_path.stem}.txt"
        gt = (_gt_detections_seg(label_file, width, height) if seg
              else _gt_detections(label_file, width, height))

        # Time just the inference (CUDA-synced so the async kernels are done).
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = model.predict(rgb, threshold=PREDICT_THRESHOLD)
        if use_cuda:
            torch.cuda.synchronize()
        inference_times.append((time.perf_counter() - t0) * 1000)
        if pred.class_id is not None and len(pred.class_id):
            # Predictions carry the original COCO category id (= yolo class + 1,
            # see yolo_coco.py) — map back to the YOLO class space of the GT.
            # Keep masks for the segmentation metric.
            pred = sv.Detections(
                xyxy=pred.xyxy,
                mask=pred.mask if seg else None,
                confidence=pred.confidence,
                class_id=np.maximum(pred.class_id - 1, 0),
            )
        else:
            pred = sv.Detections.empty()
        map_metric.update(pred, gt)

    result = map_metric.compute()
    metrics = {
        "mAP50": float(result.map50),
        "mAP75": float(result.map75),
        "mAP50-95": float(result.map50_95),
    }
    if inference_times:
        # Skip the first image (GPU warm-up) when more than one is available.
        steady = inference_times[1:] if len(inference_times) > 1 else inference_times
        metrics["inference_ms_per_image"] = float(sum(steady) / len(steady))
    save_report(task, args.commessa, args.modello, weights,
                split_dir, len(images), metrics, artifacts_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
