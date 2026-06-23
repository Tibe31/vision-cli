"""Miscellaneous utilities for classification training."""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.utils import class_weight


def show_augmentations(batch_size: int, generator) -> None:
    """Display a grid of augmented images from a Keras generator batch.

    Useful for visually verifying augmentation settings before starting a
    full training run.

    Args:
        batch_size: Number of images per batch (controls grid size).
        generator: A Keras ``ImageDataGenerator`` flow object.
    """
    x_batch, y_batch = next(generator)
    n_images = min(batch_size, len(x_batch))
    cols = int(np.sqrt(n_images))
    rows = int(np.ceil(n_images / cols))

    plt.figure(figsize=(cols * 3, rows * 3))
    for i in range(n_images):
        img = x_batch[i]
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)

        plt.subplot(rows, cols, i + 1)
        plt.imshow(img)

        if len(y_batch.shape) > 1 and y_batch.shape[1] > 1:
            label = int(np.argmax(y_batch[i]))
        else:
            label = int(y_batch[i])

        plt.title(f"Classe: {label}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


def calculate_auto_class_weights(train_generator) -> Optional[dict]:
    """Compute balanced class weights from a Keras generator.

    Args:
        train_generator: A fitted Keras ``ImageDataGenerator`` flow object
            that exposes a ``.classes`` attribute.

    Returns:
        A dict mapping class index to its weight, or ``None`` if the
        generator is unavailable.
    """
    if not train_generator:
        print("[INFO] Impossibile calcolare i class weights: train_generator non disponibile.")
        return None

    class_labels = train_generator.classes
    unique_classes = np.unique(class_labels)
    computed_weights = class_weight.compute_class_weight(
        'balanced',
        classes=unique_classes,
        y=class_labels,
    )
    weight_dict = dict(zip(unique_classes, computed_weights))
    print(f"[INFO] Class weights calcolati automaticamente: {weight_dict}")
    return weight_dict
