"""Segmentation quantitative evaluation (IoU / Dice).

Measures a trained checkpoint on a labelled split (``images`` + same-named
``masks``): each probability map is resized back to the original mask size,
thresholded, and compared with the ground truth. Reports both **dataset-wise**
IoU/Dice (aggregated TP/FP/FN over all pixels — robust to empty images) and
the **mean per-image** IoU/Dice. Results are printed and saved to
``artifacts/<commessa>/<modello>/metrics/metrics.json``.

Non-interactive by design: with no ``--model-path`` the newest ``.ckpt`` is
used.

Usage::

    python evaluate.py <commessa> <modello> [--split val] [--model-path P] [--threshold 0.5]
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms

# Ensure project root is importable (src.models).
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config_paths import PATHS, project_artifacts_path, project_config_path
from eval_utils import newest_file, resolve_split_dir, save_report
from inference_timing import InferenceTimings, synchronized_time
from segmentation.src.models.unet import SegmentationModels
from split_storage import run_split_dir


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a segmentation checkpoint (IoU/Dice).")
    parser.add_argument("commessa", help="Project number (e.g. 1230)")
    parser.add_argument("modello", help="Station/model name (e.g. st1)")
    parser.add_argument("--split", default="val", help="Labelled split to evaluate (default: val)")
    parser.add_argument("--model-path", default=None, help="Checkpoint (.ckpt); default: newest.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Mask threshold (0-1).")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    return parser


def main() -> int:
    args = get_parser().parse_args()
    data_root = Path(PATHS["data"]) / args.commessa / args.modello
    artifacts_root = project_artifacts_path(args.commessa, args.modello)

    with open(project_config_path(args.commessa, args.modello)) as f:
        config = yaml.safe_load(f) or {}
    model_cfg = config.get("model", {})
    resize_size = tuple(model_cfg.get("input_size", (512, 512)))

    split_dir = resolve_split_dir([
        run_split_dir(data_root, artifacts_root) / args.split if os.getenv("VISION_RUN_DIR")
        else data_root / "dataset" / "tmp_split" / args.split,
        data_root / "dataset" / args.split,
    ])
    if split_dir is None or not (split_dir / "images").is_dir():
        print(f"[ERROR] No labelled split '{args.split}' with images/masks found. "
              f"Esegui prima un training con auto_split.")
        return 1

    weights = args.model_path or newest_file(artifacts_root / "models", ["**/*.ckpt"])
    if not weights or not os.path.exists(weights):
        print("[ERROR] No .ckpt checkpoint found: train the model or pass --model-path.")
        return 1

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"[INFO] Checkpoint: {weights}\n[INFO] Split: {split_dir}\n[INFO] Device: {device}")

    model = SegmentationModels.load_from_checkpoint(
        weights,
        arch=model_cfg.get("architecture", "fpn"),
        encoder_name=model_cfg.get("backbone", "resnet34"),
        in_channels=model_cfg.get("in_channels", 3),
        out_classes=model_cfg.get("out_classes", 1),
    )
    model.eval().to(device)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.Resize(resize_size),
    ])

    images = sorted((split_dir / "images").glob("*.png"))
    if not images:
        print(f"[ERROR] No .png image in {split_dir / 'images'}.")
        return 1

    tp = fp = fn = 0
    per_image_iou, per_image_dice = [], []
    timings = InferenceTimings()
    with torch.no_grad():
        for img_path in images:
            image = Image.open(img_path).convert("RGB")
            mask_path = split_dir / "masks" / img_path.name
            if mask_path.exists():
                gt = (np.array(Image.open(mask_path).convert("L")) > 127)
            else:
                gt = np.zeros((image.height, image.width), dtype=bool)  # negative sample

            started = synchronized_time(device)
            inputs = transform(image).unsqueeze(0).to(device)
            forward = synchronized_time(device)
            logits = model(inputs)
            decode = synchronized_time(device)
            prob = logits.sigmoid()[0, 0].cpu().numpy()
            prob_img = Image.fromarray((prob * 255).astype(np.uint8))
            prob_full = np.array(prob_img.resize(image.size, Image.BILINEAR)) / 255.0
            pred = prob_full > args.threshold
            timings.add_boundaries(started, forward, decode, synchronized_time(device))

            i_tp = int(np.logical_and(pred, gt).sum())
            i_fp = int(np.logical_and(pred, ~gt).sum())
            i_fn = int(np.logical_and(~pred, gt).sum())
            tp, fp, fn = tp + i_tp, fp + i_fp, fn + i_fn

            union = i_tp + i_fp + i_fn
            # Both empty = perfect prediction on a negative sample.
            per_image_iou.append(i_tp / union if union else 1.0)
            denom = 2 * i_tp + i_fp + i_fn
            per_image_dice.append(2 * i_tp / denom if denom else 1.0)

    union = tp + fp + fn
    metrics = {
        "dataset_iou": tp / union if union else 1.0,
        "dataset_dice": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0,
        "mean_image_iou": float(np.mean(per_image_iou)),
        "mean_image_dice": float(np.mean(per_image_dice)),
        "threshold": args.threshold,
    }
    metrics.update(timings.metrics())
    save_report("segmentation", args.commessa, args.modello, weights,
                split_dir, len(images), metrics, artifacts_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
