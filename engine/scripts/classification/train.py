"""Classification training entry point (PyTorch).

Trains a MobileNet-based image classifier defined by a project's ``config.yaml``.
Ported from TensorFlow/Keras to PyTorch so the task can use modern (Blackwell)
GPUs on native Windows. All paths are resolved through ``config_paths`` and the
public behaviour is preserved: class-folder datasets, optional auto-split,
balanced class weights, a dual-metric best checkpoint, and ONNX export with the
best validation loss/accuracy embedded as metadata.

Usage::

    python train.py <project_number> <station_number> [--config config.yaml] [--device cpu]
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from argparse import Namespace

import matplotlib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from config_paths import PATHS, project_artifacts_path, project_config_path  # noqa: E402
from data_splitter import perform_classification_auto_split  # noqa: E402
from model.image_classification_model import ImageClassificationModel  # noqa: E402
from onnx_utils import add_onnx_metadata  # noqa: E402
from utils.callbacks import BestCheckpoint  # noqa: E402
from utils.config_loader import Config  # noqa: E402
from utils.utils import (  # noqa: E402
    build_transforms,
    calculate_auto_class_weights,
    save_augmentation_preview,
)


def parse_args() -> Namespace:
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description="Train a MobileNet image classifier (PyTorch).")
    parser.add_argument("project_number", help="Project number (e.g. 1230)")
    parser.add_argument("station_number", help="Station identifier (e.g. st1)")
    parser.add_argument("--config", default="config.yaml", help="Config filename in the station folder")
    parser.add_argument("--device", default=None, help="Force device: cuda or cpu (default: auto)")
    return parser.parse_args()


def _evaluate(model, loader, criterion, device, binary: bool) -> tuple[float, float]:
    """Return (val_loss, val_accuracy) over the loader."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(images)
            if binary:
                t = targets.float().unsqueeze(1)
                total_loss += criterion(logits, t).item() * images.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).long().squeeze(1)
            else:
                total_loss += criterion(logits, targets).item() * images.size(0)
                preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += images.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main(args: Namespace) -> None:
    """Run the full classification training pipeline."""
    artifact_root = str(project_artifacts_path(args.project_number, args.station_number))
    os.makedirs(artifact_root, exist_ok=True)

    config_path = (str(project_config_path(args.project_number, args.station_number)) if args.config == "config.yaml"
                   else os.path.join(PATHS["data"], args.project_number, args.station_number, args.config))
    config = Config(config_path)

    input_shape = config["model"]["input_shape"]  # [H, W, C]
    num_classes = int(config["model"]["num_classes"])
    binary = num_classes == 2
    batch = int(config["batch_size"])
    epochs = int(config["epochs"])

    print(f"[SUMMARY] Input image size: {input_shape}")
    print(f"[SUMMARY] Epochs: {epochs}")

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[SUMMARY] Device: {device} ({gpu})")
    if device.type == "cuda":
        # Input size is fixed, so let cuDNN autotune the best convolution kernels.
        torch.backends.cudnn.benchmark = True

    # --- Model ---
    if config.get("use_pretrained_model"):
        model = ImageClassificationModel(config.cfg, pretrained=False)
        ckpt_path = config["pretrained_model_path"]
        if not os.path.isabs(ckpt_path):
            ckpt_path = os.path.join(PATHS["artifacts"], args.project_number, args.station_number, ckpt_path)
        if not ckpt_path.endswith(".pt"):
            ckpt_path += ".pt"
        print(f"Loading pretrained model from: {ckpt_path}")
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
    else:
        print("Creating a new model from scratch (ImageNet-pretrained MobileNetV2)")
        model = ImageClassificationModel(config.cfg, pretrained=True)
    model.to(device)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"{batch}_{input_shape[0]}_{input_shape[1]}_{input_shape[2]}_{timestamp}"
    checkpoint_path = os.path.join(artifact_root, "models", f"{model_name}.pt")
    logs_dir = os.path.join(artifact_root, "logs")

    # --- Data ---
    data_root = os.path.join(PATHS["data"], args.project_number, args.station_number)
    if config["auto_split"]["enabled"]:
        print("Running dataset auto-split (classification)...")
        train_dir, val_dir, _ = perform_classification_auto_split(
            config.cfg, args.project_number, args.station_number
        )
    else:
        print("Using the already-split directories in the dataset...")
        train_dir = os.path.join(data_root, config[PATHS["training_conf_key"]])
        val_dir = os.path.join(data_root, config[PATHS["validation_conf_key"]])
    print(f"Train dir: {train_dir}\nValidation dir: {val_dir}")

    aug = config.get("augmentation", {}) or {}
    train_tf = build_transforms(input_shape, aug.get("train"))
    val_tf = build_transforms(input_shape, None)  # val: resize + ToTensor only

    train_ds = ImageFolder(train_dir, transform=train_tf)
    val_ds = ImageFolder(val_dir, transform=val_tf)
    # Parallel data loading keeps the GPU fed: with num_workers=0 image decoding
    # and augmentation run single-threaded on the main process and starve the GPU.
    num_workers = int(config.get("num_workers", 4))
    loader_kwargs: dict = {"num_workers": num_workers, "pin_memory": device.type == "cuda"}
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, **loader_kwargs)
    class_names = train_ds.classes
    print(f"[SUMMARY] DataLoader workers: {num_workers} | pin_memory: {device.type == 'cuda'}")

    if config.get("show_augmentations"):
        save_augmentation_preview(
            train_loader, os.path.join(logs_dir, f"augmentations_{model_name}.png")
        )

    # --- Loss (optionally class-weighted) ---
    out_dim = 1 if binary else num_classes
    weights_cfg = config.cfg.get("class_weights") or {}
    class_weights = None
    if weights_cfg.get("enabled", False):
        print("[INFO] Automatic class-weight computation enabled.")
        class_weights = calculate_auto_class_weights(train_ds.targets, out_dim)
        if class_weights is not None:
            class_weights = class_weights.to(device)
    else:
        print("[INFO] Class-weight computation disabled.")

    if binary:
        criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)

    # --- Optimizer + exponential LR decay (rate 0.99 every 2000 steps) ---
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: 0.99 ** (step / 2000.0)
    )

    checkpoint = BestCheckpoint(checkpoint_path, logs_dir)

    def save_fn(path: str) -> None:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "num_classes": num_classes,
                "input_shape": list(input_shape),
                "class_names": class_names,
            },
            path,
        )

    # Early stopping: stop after `patience` epochs without a saved improvement
    # (the same criterion BestCheckpoint uses to decide a checkpoint is better).
    # Absent/None/0 keeps the previous behaviour: run all the epochs.
    patience = config.get("patience")
    patience = int(patience) if patience else 0
    epochs_without_improvement = 0
    if patience:
        print(f"[SUMMARY] Early stopping: patience {patience} epochs")

    history = {"acc": [], "val_acc": [], "loss": [], "val_loss": []}
    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(images)
            if binary:
                loss = criterion(logits, targets.float().unsqueeze(1))
                preds = (torch.sigmoid(logits) >= 0.5).long().squeeze(1)
            else:
                loss = criterion(logits, targets)
                preds = logits.argmax(dim=1)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.item() * images.size(0)
            correct += (preds == targets).sum().item()
            total += images.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc = _evaluate(model, val_loader, criterion, device, binary)
        print(
            f"Epoch {epoch + 1}/{epochs} - loss: {train_loss:.4f} acc: {train_acc:.4f} "
            f"- val_loss: {val_loss:.4f} val_acc: {val_acc:.4f}"
        )
        history["acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        improved = checkpoint.update(epoch, val_acc, val_loss, save_fn)

        if patience:
            epochs_without_improvement = 0 if improved else epochs_without_improvement + 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch + 1}: no improvement for "
                      f"{patience} epochs (best model already saved).")
                break

    if not os.path.exists(checkpoint_path):  # ensure at least one checkpoint exists
        save_fn(checkpoint_path)

    print("Training complete.")
    print(f"Best model saved to: {checkpoint_path}")

    # --- Training history plot ---
    os.makedirs(logs_dir, exist_ok=True)
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(history["acc"], label="Training Accuracy")
    plt.plot(history["val_acc"], label="Validation Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history["loss"], label="Training Loss")
    plt.plot(history["val_loss"], label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plot_path = os.path.join(logs_dir, f"training_history_{model_name}.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Plot saved to: {plot_path}")

    _export_onnx(checkpoint_path, model_name, input_shape, artifact_root, checkpoint, device)
    print(f"BEST_MODEL_PATH:{checkpoint_path}")


def _export_onnx(checkpoint_path, model_name, input_shape, artifact_root, checkpoint, device) -> None:
    """Export the best checkpoint to ONNX with performance metadata (native torch)."""
    print("\n--- Starting ONNX conversion ---")
    onnx_dir = os.path.join(artifact_root, "onnx_models")
    os.makedirs(onnx_dir, exist_ok=True)
    output_onnx_path = os.path.join(onnx_dir, f"{model_name}.onnx")

    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        cfg = {"model": {
            "input_shape": state["input_shape"],
            "num_classes": state["num_classes"],
            "dropout": 0.0,
            "gaussian_noise": 0.0,
        }}
        model = ImageClassificationModel(cfg, pretrained=False)
        model.load_state_dict(state["state_dict"])
        model.eval()

        h, w, c = int(input_shape[0]), int(input_shape[1]), int(input_shape[2])
        dummy = torch.randn(1, c, h, w)
        torch.onnx.export(
            model, dummy, output_onnx_path,
            input_names=["input"], output_names=["output"], opset_version=12,
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        )
        print(f"ONNX conversion complete. Model saved to: {output_onnx_path}")

        # Use the metrics of the epoch actually saved to disk (best_* are
        # independent baselines and may mix metrics from different epochs).
        best_loss, best_acc = checkpoint.saved_loss, checkpoint.saved_accuracy
        if np.isfinite(best_loss) and np.isfinite(best_acc):
            metadata = {
                "best_val_loss": f"{best_loss:.4f}",
                "best_val_accuracy": f"{best_acc:.4f}",
            }
            if add_onnx_metadata(output_onnx_path, metadata, logger=print):
                print(f"Metadata added: best_val_loss={best_loss:.4f}, best_val_accuracy={best_acc:.4f}")
        else:
            print("[WARN] Invalid metrics, metadata not added.")
    except Exception as exc:  # noqa: BLE001
        print(f"\n--- ERROR during ONNX conversion: {exc} ---")


if __name__ == "__main__":
    sys.exit(main(parse_args()))
