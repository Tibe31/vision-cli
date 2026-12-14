"""Classification inference/testing entry point (PyTorch).

Loads a trained ``.pt`` checkpoint, runs inference over a folder of
class-labelled images, writes class predictions and scores to predictions.json, and prints a
confusion matrix (plus the optimal F1 threshold for binary problems).

Usage::

    python test.py <commessa> <modello> <images_path> <outputs_path> <model_dir> [--threshold 0.5]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np
import torch
from classification.preprocessing import preprocess_image
from config_paths import project_config_path
from inference_timing import InferenceTimings, synchronized_time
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


def load_onnx(onnx_path: str, device: str = "auto"):
    """Open an ONNX classification model; return (session, input_name, input_shape, num_classes).

    The exported model takes a ``(batch, C, H, W)`` input in [0, 1] (same as the
    PyTorch path — no ImageNet normalisation) and outputs ``(batch, num_classes)``
    logits, so downstream sigmoid/softmax is unchanged.
    """
    import onnxruntime as ort

    available = ort.get_available_providers()
    if device == "cuda" and "CUDAExecutionProvider" not in available:
        raise RuntimeError("CUDAExecutionProvider is unavailable for classification ONNX.")
    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                 if device != "cpu" and "CUDAExecutionProvider" in available
                 else ["CPUExecutionProvider"])
    session = ort.InferenceSession(onnx_path, providers=providers)
    inp, out = session.get_inputs()[0], session.get_outputs()[0]
    _, c, h, w = inp.shape  # (batch, C, H, W); C/H/W are fixed
    input_shape = (int(h), int(w), int(c))
    # A binary model emits a single sigmoid logit -> num_classes 2 (matching the
    # PyTorch path, which reads it from the checkpoint); N>1 outputs are N classes.
    out_dim = int(out.shape[-1])
    num_classes = 2 if out_dim == 1 else out_dim
    return session, inp.name, input_shape, num_classes


def load_openvino(xml_path: str, device: str = "auto"):
    """Open an OpenVINO IR classification model; return (compiled, out_port, input_shape, num_classes).

    Same input/output contract as the ONNX model (the IR is converted from it):
    ``(batch, C, H, W)`` input in [0, 1], ``(batch, num_classes)`` logits.
    """
    import openvino as ov

    core = ov.Core()
    if device == "cuda" and "GPU" not in core.available_devices:
        raise RuntimeError("OpenVINO GPU is unavailable for classification.")
    device = ("CPU" if device == "cpu" else
              "GPU" if "GPU" in core.available_devices else "CPU")
    compiled = core.compile_model(core.read_model(xml_path), device)
    inp, out = compiled.input(0), compiled.output(0)
    # The batch axis may be dynamic (exported with dynamic_axes), so read the
    # static C/H/W and class dims from the partial shape rather than .shape.
    ips, ops = inp.get_partial_shape(), out.get_partial_shape()
    c, h, w = ips[1].get_length(), ips[2].get_length(), ips[3].get_length()
    input_shape = (int(h), int(w), int(c))
    out_dim = ops[len(ops) - 1].get_length()
    num_classes = 2 if out_dim == 1 else out_dim
    return compiled, out, input_shape, num_classes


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

    config_path = str(project_config_path(args.commessa, args.modello))
    print(f"[INFO] Project: {args.commessa} / {args.modello}")
    try:
        config = Config(path=config_path)
    except FileNotFoundError:
        print(f"[ERROR] Configuration file not found at: {config_path}")
        return

    if args.model_path:  # non-interactive: explicit checkpoint from the CLI
        if not os.path.exists(args.model_path):
            print(f"[ERROR] Checkpoint not found: {args.model_path}")
            return
        model_path = args.model_path
    else:
        model_path = select_model_interactively(args.model_dir, file_extension=".pt")
    if not model_path:
        return

    device = torch.device(args.device) if args.device and args.device != "auto" else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    # The engine is implied by the model file's extension: .onnx -> ONNX Runtime,
    # .xml -> OpenVINO, otherwise the PyTorch checkpoint.
    lower = model_path.lower()
    started = synchronized_time()
    model = session = input_name = compiled = ov_out = None
    if lower.endswith(".onnx"):
        engine_kind = "onnx"
        session, input_name, input_shape, num_classes = load_onnx(model_path, args.device or "auto")
        engine = f"ONNX ({'/'.join(session.get_providers())})"
    elif lower.endswith(".xml"):
        engine_kind = "openvino"
        compiled, ov_out, input_shape, num_classes = load_openvino(model_path, args.device or "auto")
        engine = "OpenVINO"
    else:
        engine_kind = "pytorch"
        model, input_shape, num_classes = load_model(model_path, device)
        engine = f"PyTorch ({'GPU' if device.type == 'cuda' else 'CPU'})"
    load_ms = (synchronized_time(device if engine_kind == "pytorch" else None) - started) * 1000
    timing_device = device if engine_kind == "pytorch" else None
    timings = InferenceTimings()
    print(f"[INFO] Engine: {engine}")
    print(f"[INFO] Loading model: {model_path}...")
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
    predictions = []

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
            start = synchronized_time(timing_device)
            rgb = preprocess_image(image_bgr, h, w)

            if engine_kind == "pytorch":
                inp = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
            else:
                inp = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None])
            forward = synchronized_time(timing_device)
            if engine_kind == "onnx":
                raw = session.run(None, {input_name: inp})[0]
            elif engine_kind == "openvino":
                raw = compiled(inp)[ov_out]
            else:
                with torch.no_grad():
                    raw = model(inp)
            decode = synchronized_time(timing_device)
            logits = raw if engine_kind == "pytorch" else torch.from_numpy(np.asarray(raw))

            with torch.no_grad():
                if num_classes == 2:
                    score = float(torch.sigmoid(logits)[0, 0])
                    pred_probs.append(score)
                    pred_idx = 1 if score >= threshold else 0
                else:
                    probs = torch.softmax(logits, dim=1)[0]
                    pred_idx = int(probs.argmax())
                    score = float(probs[pred_idx])

            timings.add_boundaries(start, forward, decode, synchronized_time(timing_device))
            gt_labels.append(class_to_idx[true_class])
            pred_labels.append(int(pred_idx))

            predictions.append({"image": f"{true_class}/{img_name}", "predicted_class_index": pred_idx,
                                "score": score})

    with open(os.path.join(args.outputs_path, "predictions.json"), "w", encoding="utf-8") as report:
        json.dump(predictions, report, indent=2)
    timings.save(args.outputs_path, model_path, engine,
                 timing_device or (session.get_providers()[0] if session else compiled.get_property("EXECUTION_DEVICES")),
                 load_ms)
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
