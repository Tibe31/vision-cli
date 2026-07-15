"""Utility functions for dataset splitting, config loading and previews."""

import os

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")  # headless: save previews to file, never block on a window
import matplotlib.pyplot as plt  # noqa: E402


def show_augmentation_samples(data_module, out_path, num_pairs=5):
    """Save a grid of augmented image/mask pairs to ``out_path`` (PNG).

    Lets the user visually verify the augmentation settings without blocking
    the training run: the old implementation opened ``plt.show()`` windows that
    had to be closed by hand (and hung on headless machines).

    Args:
        data_module (SegmentationDataModule): The data module with augmentations.
        out_path (str): Destination PNG file path.
        num_pairs (int): Number of image/mask pairs to render.
    """
    data_module.setup()
    dataset_with_aug = data_module.train_dataset
    print("Augmentation transforms being used:")
    print(data_module.get_training_augmentation())

    num_pairs = min(num_pairs, len(dataset_with_aug))
    if num_pairs == 0:
        print("[WARN] Nessuna immagine disponibile per l'anteprima augmentation.")
        return

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(num_pairs, 2, figsize=(8, 4 * num_pairs), squeeze=False)
    for i in range(num_pairs):
        augmented_image, augmented_mask = dataset_with_aug[i]
        augmented_np = augmented_image.numpy() if hasattr(augmented_image, "numpy") else augmented_image
        mask_np = augmented_mask.numpy() if hasattr(augmented_mask, "numpy") else augmented_mask
        # Denormalize the image for display
        augmented_denorm = np.clip(augmented_np.transpose(1, 2, 0) * std + mean, 0, 1)
        if len(mask_np.shape) == 3:
            mask_np = mask_np[0]  # Remove channel dimension if present
        axes[i][0].imshow(augmented_denorm)
        axes[i][0].set_title(f"Augmented Image {i + 1}")
        axes[i][0].axis("off")
        axes[i][1].imshow(mask_np, cmap="gray")
        axes[i][1].set_title(f"Augmented Mask {i + 1}")
        axes[i][1].axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)
    print(f"[INFO] Anteprima augmentation salvata in: {out_path}")

def load_config(config_path):
    """
    Load a YAML configuration file.
    Args:
        config_path (str): Path to the YAML config file.
    Returns:
        dict: Parsed configuration dictionary.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return config
