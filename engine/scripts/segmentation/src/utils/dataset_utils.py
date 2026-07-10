"""Utility functions for dataset splitting, config loading and previews."""

import os
import random
import shutil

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

def split_dataset(config, dataset_root, ext='.png', seed=42):
    """
    Split the dataset into train, val, and test folders with images and masks.

    Reads ``<dataset_root>/[source_dir/]images`` + ``masks`` and writes the
    splits under ``<dataset_root>/<output_dir>/{train,val,test}/{images,masks}``.
    Ratios come from ``config['split_ratios']``.

    Args:
        config (dict): Configuration dictionary.
        dataset_root (str): Absolute path to the root of the dataset for the current project.
        ext (str): File extension to filter images (default: '.png')
        seed (int): Random seed for reproducibility

    Returns:
        str | None: Absolute path of the split directory (to be used as the
        datamodule's ``splits_dir``), or ``None`` on error.
    """
    auto_split_cfg = config.get('auto_split', {})
    # source_dir is optional: empty/'.'/missing means the dataset root itself
    # (the project scaffold creates dataset/images + dataset/masks directly).
    source_folder = auto_split_cfg.get('source_dir') or ''
    if source_folder == '.':
        source_folder = ''
    output_folder = auto_split_cfg.get('output_dir')

    if not output_folder:
        print("Error: 'output_dir' must be defined in 'auto_split' config.")
        return None

    # Construct absolute paths
    images_dir = os.path.join(dataset_root, source_folder, 'images')
    masks_dir = os.path.join(dataset_root, source_folder, 'masks')
    split_dir = os.path.join(dataset_root, output_folder)

    print(f"Source images directory: {images_dir}")
    print(f"Destination splits directory: {split_dir}")

    split_config = config.get('split_ratios', {
        'train': 0.7,
        'val': 0.15,
        'test': 0.15
    })
    train_ratio = split_config.get('train', 0.7)
    val_ratio = split_config.get('val', 0.15)

    if not os.path.isdir(images_dir):
        print(f"Error: Source images directory not found at {images_dir}")
        return None

    # Gather and shuffle all image files
    all_files = [f for f in os.listdir(images_dir) if f.endswith(ext)]
    random.seed(seed)
    random.shuffle(all_files)

    n_total = len(all_files)
    n_train = int(train_ratio * n_total)
    n_val = int(val_ratio * n_total)

    train_files = all_files[:n_train]
    val_files = all_files[n_train:n_train+n_val]
    test_files = all_files[n_train+n_val:]

    splits = {'train': train_files, 'val': val_files, 'test': test_files}

    for split, files in splits.items():
        if not files:
            continue
        split_images_dir = os.path.join(split_dir, split, 'images')
        split_masks_dir = os.path.join(split_dir, split, 'masks')
        os.makedirs(split_images_dir, exist_ok=True)
        os.makedirs(split_masks_dir, exist_ok=True)
        for fname in files:
            src_img = os.path.join(images_dir, fname)
            src_mask = os.path.join(masks_dir, fname)
            dst_img = os.path.join(split_images_dir, fname)
            dst_mask = os.path.join(split_masks_dir, fname)
            shutil.copy2(src_img, dst_img)
            if os.path.exists(src_mask):
                shutil.copy2(src_mask, dst_mask)
            else:
                print(f"Warning: mask not found for {fname}, skipping mask copy.")
    print(f"Splits created in {split_dir}!")
    print(f"Train: {len(train_files)} images ({train_ratio*100:.1f}%)")
    print(f"Val: {len(val_files)} images ({val_ratio*100:.1f}%)")
    print(f"Test: {len(test_files)} images ({100 - (train_ratio*100 + val_ratio*100):.1f}%)")
    return split_dir
