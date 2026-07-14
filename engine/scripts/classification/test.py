"""Classification inference/testing entry point (PyTorch).

Loads a trained ``.pt`` checkpoint, runs inference over a folder of
class-labelled images, saves the annotated images (filename prefixed with the
score for binary or the predicted class for multi-class), and prints a
confusion matrix (plus the optimal F1 threshold for binary problems).

Usage::

    python test.py <commessa> <modello> <images_path> <outputs_path> <model_dir> [--threshold 0.5]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

import cv2
import numpy as np
import torch
from config_paths import PATHS
from model.image_classification_model import ImageClassificationModel
from shared_utils import select_model_interactively
from sklearn.metrics import confusion_matrix, f1_score
from utils.config_loader import Config

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def find_best_threshold(labels, scores) -> tuple[float, float]:
    """Return the (threshold, macro-F1) maximising F1 for a binary problem."""
    best_f1, best_threshold = 0.0, 0.0
    for threshold in np.linspace(0, 1, num=100):
        predicted = (np.array(scores) >= threshold).astype(int)
        f1 = f1_score(labels, predicted, average="macro")
        if f1 > best_f1:
            best_f1, best_threshold = f1, threshold
    return best_threshold, best_f1


def load_model(checkpoint_path: str, device: torch.device):
    """Rebuild the model from a checkpoint and return (model, input_shape, num_classes)."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    input_shape = state["input_shape"]
    num_classes = int(state["num_classes"])
    cfg = {"model": {
        "input_shape": input_shape, "num_classes": num_classes,
        "dropout": 0.0, "gaussian_noise": 0.0,
    }}
    model = ImageClassificationModel(cfg, pretrained=False)
    model.load_state_dict(state["state_dict"])
    model.eval().to(device)
    return model, input_shape, num_classes


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive classification testing (PyTorch).")
    parser.add_argument("commessa", help="Project ID (e.g. 1870)")
    parser.add_argument("modello", help="Model name (e.g. st1)")
    parser.add_argument("images_path", help="Directory of test images (class sub-folders).")
    parser.add_argument("outputs_path", help="Output directory.")
    parser.add_argument("model_dir", help="Directory containing the trained checkpoint(s).")
    parser.add_argument("--threshold", type=float, default=None, help="Override threshold (0-1).")
    parser.add_argument("--device", default=None, help="Force device: cuda or cpu (default: auto)")
    parser.add_argument("--model-path", default=None,
                        help="Checkpoint (.pt) to use; skips the interactive selection.")
    args = parser.parse_args()

    config_path = os.path.join(PATHS["data"], args.commessa, args.modello, "config.yaml")
    print(f"[INFO] Project: {args.commessa} / {args.modello}")
    try:
        config = Config(path=config_path)
    except FileNotFoundError:
        print(f"[ERROR] Configuration file not found at: {config_path}")
        return

    if args.model_path:  # non-interactive: explicit checkpoint from the CLI
        if not os.path.exists(args.model_path):
            print(f"[ERRORE] Checkpoint non trovato: {args.model_path}")
            return
        model_path = args.model_path
    else:
        model_path = select_model_interactively(args.model_dir, file_extension=".pt")
    if not model_path:
        return

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"[INFO] Inferenza su {'GPU' if device.type == 'cuda' else 'CPU'} (device={device}).")
    print(f"[INFO] Loading model: {model_path}...")
    model, input_shape, num_classes = load_model(model_path, device)
    print(f"[INFO] Number of classes: {num_classes}")

    if os.path.exists(args.outputs_path):
        shutil.rmtree(args.outputs_path)
    os.makedirs(args.outputs_path, exist_ok=True)

    threshold = args.threshold if args.threshold is not None else config["test"]["threshold"]
    h, w = int(input_shape[0]), int(input_shape[1])

    # Class folders sorted alphabetically -> index, mirroring how ImageFolder
    # assigned labels at training time. Works with any folder name ("0"/"1" as
    # well as "cane"/"gatto"); files in images_path are ignored.
    class_names = sorted(
        d for d in os.listdir(args.images_path)
        if os.path.isdir(os.path.join(args.images_path, d))
    )
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    for cls_name in class_names:
        os.makedirs(os.path.join(args.outputs_path, str(cls_name)), exist_ok=True)

    count = 0
    gt_labels, pred_labels, pred_probs = [], [], []

    for true_class in class_names:
        dir_path = os.path.join(args.images_path, true_class)
        if not os.path.isdir(dir_path):
            continue
        print(f"[INFO] Analyzing class: {true_class}")
        for img_name in os.listdir(dir_path):
            image_bgr = cv2.imread(os.path.join(dir_path, img_name))
            if image_bgr is None:
                print(f"[WARN] Skipping invalid image: {img_name}")
                continue
            count += 1
            resized = cv2.resize(image_bgr, (w, h))
            # BGR->RGB, [0,1], CHW (matches training's ToTensor on RGB PIL images)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(tensor)
                if num_classes == 2:
                    score = float(torch.sigmoid(logits)[0, 0])
                    pred_probs.append(score)
                    pred_idx = 1 if score >= threshold else 0
                    prefix = f"{score:.6f}"
                else:
                    probs = torch.softmax(logits, dim=1)[0]
                    pred_idx = int(probs.argmax())
                    score = float(probs[pred_idx])
                    prefix = str(pred_idx)

            gt_labels.append(class_to_idx[true_class])
            pred_labels.append(int(pred_idx))

            base_name = "_".join(img_name.split("_")[1:]) if "_" in img_name else img_name
            out_path = os.path.join(args.outputs_path, str(true_class), f"{prefix}_{base_name}")
            cv2.imwrite(out_path, image_bgr)

    print(f"\n[INFO] Total images analyzed: {count}")
    if count == 0:
        return

    if num_classes == 2:
        best_threshold, best_f1 = find_best_threshold(gt_labels, pred_probs)
        print(f"[INFO] Best threshold found: {best_threshold:.3f} | Optimal F1: {best_f1:.3f}")
        final_predictions = (np.array(pred_probs) >= best_threshold).astype(int)
        cm = confusion_matrix(gt_labels, final_predictions, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        print("\n[INFO] Confusion Matrix (righe=reali, colonne=predette):")
        print("            Pred 0   Pred 1")
        print(f"  Real 0 |  {tn:^6} | {fp:^6}")
        print(f"  Real 1 |  {fn:^6} | {tp:^6}")
        print(f"\nTP={tp}  TN={tn}  FP={fp}  FN={fn}")
    else:
        cm = confusion_matrix(gt_labels, pred_labels)
        print("\n[INFO] Confusion Matrix (righe=reali, colonne=predette):")
        print(cm)


if __name__ == "__main__":
    # Ensure the shared scripts/ directory is importable when run as a script.
    sys.exit(main())
