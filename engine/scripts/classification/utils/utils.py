"""Miscellaneous utilities for classification training (PyTorch)."""

from __future__ import annotations

import os

import matplotlib
import numpy as np
import torch
from sklearn.utils import class_weight
from torchvision import transforms

matplotlib.use("Agg")  # headless: save previews to file, never block on a window
import matplotlib.pyplot as plt  # noqa: E402


def build_transforms(input_shape, aug: dict | None) -> transforms.Compose:
    """Build a torchvision transform pipeline from a Keras-style augmentation dict.

    Only the augmentation keys used by the project templates are honoured; the
    rest are ignored. Output tensors are in [0, 1] (``ToTensor``), matching the
    old ``rescale=1/255`` pipeline — no ImageNet normalisation.

    Args:
        input_shape: ``[H, W, C]`` from config.
        aug: Keras ``ImageDataGenerator``-style parameters (may be ``None``).
    """
    h, w = int(input_shape[0]), int(input_shape[1])
    aug = aug or {}
    ops: list = [transforms.Resize((h, w))]

    rotation = aug.get("rotation_range")
    zoom = aug.get("zoom_range")
    tx = aug.get("width_shift_range")
    ty = aug.get("height_shift_range")
    affine_kwargs: dict = {}
    if rotation:
        affine_kwargs["degrees"] = float(rotation)
    if zoom:
        affine_kwargs["scale"] = (1.0 - float(zoom), 1.0 + float(zoom))
    if tx or ty:
        affine_kwargs["translate"] = (float(tx or 0), float(ty or 0))
    if affine_kwargs:
        affine_kwargs.setdefault("degrees", 0)
        ops.append(transforms.RandomAffine(fill=0, **affine_kwargs))

    brightness = aug.get("brightness_range")
    if brightness:
        lo, hi = float(brightness[0]), float(brightness[1])
        ops.append(transforms.ColorJitter(brightness=(lo, hi)))

    if aug.get("horizontal_flip"):
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    if aug.get("vertical_flip"):
        ops.append(transforms.RandomVerticalFlip(p=0.5))

    ops.append(transforms.ToTensor())  # HWC uint8 -> CHW float in [0, 1]
    return transforms.Compose(ops)


def save_augmentation_preview(loader, out_path: str, max_images: int = 16) -> None:
    """Save a grid of augmented images from one batch to ``out_path`` (PNG)."""
    try:
        images, labels = next(iter(loader))
    except StopIteration:
        return
    n = min(max_images, images.shape[0])
    cols = max(int(np.sqrt(n)), 1)
    rows = int(np.ceil(n / cols))
    plt.figure(figsize=(cols * 3, rows * 3))
    for i in range(n):
        img = images[i].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        plt.subplot(rows, cols, i + 1)
        plt.imshow(img)
        plt.title(f"Classe: {int(labels[i])}")
        plt.axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close()
    print(f"[INFO] Anteprima augmentation salvata in: {out_path}")


def calculate_auto_class_weights(targets, num_out: int) -> torch.Tensor | None:
    """Compute balanced class weights from a list of integer targets.

    Args:
        targets: Sequence of integer class indices (e.g. ``ImageFolder.targets``).
        num_out: Number of output units of the model (1 for binary, else N).

    Returns:
        For binary models (``num_out == 1``) a 1-element tensor usable as
        ``pos_weight`` for ``BCEWithLogitsLoss``; for multi-class a length-N
        tensor usable as the ``weight`` of ``CrossEntropyLoss``. ``None`` if it
        cannot be computed.
    """
    targets = np.asarray(list(targets))
    if targets.size == 0:
        print("[INFO] Impossibile calcolare i class weights: nessun target.")
        return None

    classes = np.unique(targets)
    weights = class_weight.compute_class_weight("balanced", classes=classes, y=targets)
    weight_map = dict(zip(classes.tolist(), weights.tolist()))
    print(f"[INFO] Class weights calcolati automaticamente: {weight_map}")

    if num_out == 1:
        # pos_weight = weight(positive) / weight(negative) for the single logit.
        w_pos = weight_map.get(1, 1.0)
        w_neg = weight_map.get(0, 1.0)
        return torch.tensor([w_pos / max(w_neg, 1e-8)], dtype=torch.float32)

    full = np.ones(num_out, dtype=np.float32)
    for cls, w in weight_map.items():
        if 0 <= int(cls) < num_out:
            full[int(cls)] = w
    return torch.tensor(full, dtype=torch.float32)
