"""Classification quantitative evaluation (PyTorch).

Measures a trained checkpoint on a **labelled** class-folder split and reports
real metrics: accuracy, per-class precision/recall/F1, confusion matrix and —
for binary problems — ROC AUC plus the F1-optimal threshold. Results are
printed and saved to ``artifacts/<commessa>/<modello>/metrics/metrics.json``.

Non-interactive by design: with no ``--model-path`` the newest ``.pt``
checkpoint is used.

Usage::

    python evaluate.py <commessa> <modello> [--split val] [--model-path P] [--device cpu]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from config_paths import PATHS, project_artifacts_path, project_config_path
from eval_utils import newest_file, resolve_split_dir, save_report
from inference_timing import InferenceTimings, synchronized_time
from model.image_classification_model import ImageClassificationModel
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from split_storage import run_split_dir
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from utils.config_loader import Config
from utils.utils import build_transforms


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a classification checkpoint.")
    parser.add_argument("commessa", help="Project number (e.g. 1230)")
    parser.add_argument("modello", help="Station/model name (e.g. st1)")
    parser.add_argument("--split", default="val", help="Labelled split to evaluate (default: val)")
    parser.add_argument("--model-path", default=None, help="Checkpoint (.pt); default: newest.")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    return parser


def main() -> int:
    args = get_parser().parse_args()
    data_root = os.path.join(PATHS["data"], args.commessa, args.modello)
    artifacts_root = str(project_artifacts_path(args.commessa, args.modello))

    config = Config(str(project_config_path(args.commessa, args.modello)))

    split_dir = resolve_split_dir([
        run_split_dir(data_root, artifacts_root) / args.split
        if os.getenv("VISION_RUN_DIR") else os.path.join(data_root, "tmp_split", args.split),
        os.path.join(data_root, config.get(PATHS["training_conf_key"] if args.split == "train"
                                           else PATHS["validation_conf_key"], args.split)),
    ])
    if split_dir is None:
        print(f"[ERROR] No labelled split '{args.split}' found "
              f"(looked in tmp_split/{args.split}). Run a training with auto_split first.")
        return 1

    weights = args.model_path or newest_file(
        os.path.join(artifacts_root, "models"), ["*.pt", "**/*.pt"]
    )
    if not weights or not os.path.exists(weights):
        print("[ERROR] No .pt checkpoint found: train the model or pass --model-path.")
        return 1

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"[INFO] Checkpoint: {weights}\n[INFO] Split: {split_dir}\n[INFO] Device: {device}")

    state = torch.load(weights, map_location="cpu", weights_only=True)
    input_shape = state["input_shape"]
    num_classes = int(state["num_classes"])
    binary = num_classes == 2
    model = ImageClassificationModel(
        {"model": {"input_shape": input_shape, "num_classes": num_classes,
                   "dropout": 0.0, "gaussian_noise": 0.0}},
        pretrained=False,
    )
    model.load_state_dict(state["state_dict"])
    model.eval().to(device)

    dataset = ImageFolder(str(split_dir), transform=build_transforms(input_shape, None))
    loader = DataLoader(dataset, batch_size=int(config.get("batch_size", 16)), shuffle=False)
    class_names = dataset.classes

    y_true, y_pred, y_score = [], [], []
    threshold = float((config.get("test") or {}).get("threshold", 0.5))
    timings = InferenceTimings()
    with torch.no_grad():
        started = synchronized_time(device)
        for images, targets in loader:
            images = images.to(device)
            forward = synchronized_time(device)
            logits = model(images)
            decode = synchronized_time(device)
            if binary:
                scores = torch.sigmoid(logits)[:, 0].cpu().numpy()
                y_score.extend(scores.tolist())
                y_pred.extend((scores >= threshold).astype(int).tolist())
            else:
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                y_pred.extend(probs.argmax(axis=1).tolist())
            end = synchronized_time(device)
            timings.add_boundaries(started, forward, decode, end, images=len(images))
            y_true.extend(targets.numpy().tolist())
            started = synchronized_time(device)

    if not y_true:
        print(f"[ERROR] No image found in {split_dir}.")
        return 1

    report = classification_report(
        y_true, y_pred, target_names=[str(c) for c in class_names],
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)
    metrics: dict = {
        "accuracy": float(report["accuracy"]),
        "precision_macro": float(report["macro avg"]["precision"]),
        "recall_macro": float(report["macro avg"]["recall"]),
        "f1_macro": float(report["macro avg"]["f1-score"]),
        "per_class": {
            str(c): {k: float(v) for k, v in report[str(c)].items()}
            for c in class_names
        },
        "confusion_matrix": cm.tolist(),
        "class_names": [str(c) for c in class_names],
    }
    if binary and len(set(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
        thresholds = np.linspace(0, 1, 101)
        f1s = [f1_score(y_true, (np.array(y_score) >= t).astype(int),
                        average="macro", zero_division=0) for t in thresholds]
        best = int(np.argmax(f1s))
        metrics["best_f1_threshold"] = float(thresholds[best])
        metrics["best_f1"] = float(f1s[best])

    metrics.update(timings.metrics())
    save_report("classification", args.commessa, args.modello, weights,
                split_dir, len(y_true), metrics, artifacts_root)
    print("\nConfusion matrix (righe=reali, colonne=predette):")
    print(cm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
