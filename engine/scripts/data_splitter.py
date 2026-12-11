"""Unified dataset auto-split for every task layout.

Every task used to ship its own splitter (object detection, classification,
segmentation) with subtly different semantics — different config keys,
different determinism, different edge-case handling. That divergence is where
the "auto-split trains on the wrong folder" class of bugs came from. This
module now hosts a single partitioning engine plus one adapter per dataset
layout:

* **Paired folders** (object detection, RF-DETR, segmentation): an ``images``
  directory with a companion directory (``labels`` with ``<stem>.txt`` files,
  or ``masks`` with same-named files). Split output:
  ``<output>/{train,val,test}/{images,<companion>}``.
* **Class folders** (classification): one sub-directory per class; the split
  is stratified per class. Split output:
  ``<output>/{train,val,test}/<class>/``.

Shared guarantees (all splits):

* **Shared files**: splits link to the dataset images and companion files.
* **Deterministic**: shuffling is seeded (``auto_split.seed``, default 42), so
  re-running a training reproduces the same split.
* **At least one validation item** per group when the val ratio is > 0 — an
  empty val split would crash the task's datamodule on small datasets.
* **Fresh output**: the output directory is recreated on every run, so stale
  files from a previous split can never leak into the new one.
"""

import os
import random
import shutil
from pathlib import Path

from config_paths import PATHS
from split_storage import link_dataset_file, save_split, temporary_input_dir

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Core partitioning engine
# ---------------------------------------------------------------------------

def _partition(items, val_ratio, test_ratio, seed):
    """Deterministically shuffle ``items`` and partition them into splits.

    Args:
        items: Sequence of items to distribute.
        val_ratio: Fraction of items for the validation split (0-1).
        test_ratio: Fraction of items for the test split (0-1).
        seed: Random seed for the shuffle.

    Returns:
        dict: ``{"train": [...], "val": [...], "test": [...]}``. Guarantees at
        least one validation item when ``val_ratio > 0`` and items exist. If
        ``val_ratio + test_ratio >= 1`` the ratios are rescaled proportionally
        and the train split is left empty.
    """
    items = list(items)
    random.Random(seed).shuffle(items)
    n = len(items)

    val_ratio = max(float(val_ratio or 0.0), 0.0)
    test_ratio = max(float(test_ratio or 0.0), 0.0)
    total = val_ratio + test_ratio
    if total >= 1.0 and total > 0:
        print("[WARN] val + test >= 1. No train samples; rescaling proportionally.")
        val_ratio, test_ratio = val_ratio / total, test_ratio / total
        n_val = round(n * val_ratio)
        n_test = n - n_val
        n_train = 0
    else:
        n_val = int(n * val_ratio)
        n_test = int(n * test_ratio)
        if val_ratio > 0 and n > 0 and n_val == 0:
            n_val = 1  # never leave the validation split empty
        n_train = max(n - n_val - n_test, 0)

    return {
        "train": items[:n_train],
        "val": items[n_train:n_train + n_val],
        "test": items[n_train + n_val:n_train + n_val + n_test],
    }


def _fresh_dir(path):
    """Recreate ``path`` empty (removes any stale content from previous runs)."""
    path = Path(path)
    if path.exists():
        print(f"Cleaning the existing output directory: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _reject_repairable_jpeg(path):
    # Ultralytics may rewrite JPEGs with a missing end marker in-place.
    # Split files share storage with the original dataset.
    with path.open("rb") as image:
        if image.read(2) != b"\xff\xd8":
            return
        image.seek(-2, os.SEEK_END)
        if image.read(2) != b"\xff\xd9":
            raise ValueError(f"JPEG has a missing end marker. Repair the dataset image before training: {path}")


def _list_images(directory, extensions):
    """Return the image files in ``directory`` filtered by extension."""
    return sorted(
        f for f in Path(directory).iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    )


# ---------------------------------------------------------------------------
# Layout adapters
# ---------------------------------------------------------------------------

def split_paired_folders(source_root, output_dir, companion, companion_for,
                         val_ratio, test_ratio, seed=42,
                         extensions=IMAGE_EXTENSIONS):
    """Split an ``images`` + companion-folder dataset.

    Args:
        source_root: Directory containing ``images/`` and ``<companion>/``.
        output_dir: Output directory (recreated fresh).
        companion: Companion folder name (``"labels"`` or ``"masks"``).
        companion_for: Callable mapping an image ``Path`` to its companion
            *filename* (e.g. ``lambda p: p.stem + ".txt"``).
        val_ratio: Fraction for the validation split.
        test_ratio: Fraction for the test split.
        seed: Shuffle seed (deterministic split).
        extensions: Image extensions to include.

    Returns:
        dict[str, Path]: split name -> ``<output_dir>/<split>`` (each contains
        ``images/`` and ``<companion>/``). Images without a companion file are
        included as negative samples.
    """
    source_root = Path(source_root)
    images_dir = source_root / "images"
    companion_dir = source_root / companion
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Source images directory not found: {images_dir}")
    if not companion_dir.is_dir():
        print(f"[WARN] '{companion}' folder not found in {source_root}. "
              f"Only the images will be split.")

    output_dir = _fresh_dir(output_dir)
    partition = _partition(_list_images(images_dir, extensions), val_ratio, test_ratio, seed)

    result = {}
    for split in SPLITS:
        split_images = output_dir / split / "images"
        split_companion = output_dir / split / companion
        split_images.mkdir(parents=True, exist_ok=True)
        split_companion.mkdir(parents=True, exist_ok=True)
        for img_path in partition[split]:
            if companion == "labels":
                _reject_repairable_jpeg(img_path)
            link_dataset_file(img_path, split_images / img_path.name)
            companion_path = companion_dir / companion_for(img_path)
            if companion_path.exists():
                link_dataset_file(companion_path, split_companion / companion_path.name)
        result[split] = output_dir / split

    counts = {s: len(partition[s]) for s in SPLITS}
    print(f"Split complete: {counts['train']} train, {counts['val']} val, "
          f"{counts['test']} test images linked.")
    return result


def split_class_folders(source_root, output_dir, val_ratio, test_ratio,
                        seed=42, extensions=IMAGE_EXTENSIONS):
    """Split a class-folder dataset, stratified per class.

    Args:
        source_root: Directory containing one sub-directory per class.
        output_dir: Output directory (recreated fresh).
        val_ratio: Fraction for the validation split (per class).
        test_ratio: Fraction for the test split (per class).
        seed: Shuffle seed (deterministic split).
        extensions: Image extensions to include.

    Returns:
        dict[str, Path]: split name -> ``<output_dir>/<split>`` (each contains
        one folder per class). Guarantees at least one val image per class
        when ``val_ratio > 0``.
    """
    source_root = Path(source_root)
    class_dirs = [d for d in source_root.iterdir() if d.is_dir()]
    if not class_dirs:
        raise FileNotFoundError(f"No class sub-folders found in {source_root}")

    output_dir = _fresh_dir(output_dir)
    for split in SPLITS:
        (output_dir / split).mkdir(parents=True, exist_ok=True)

    for class_dir in class_dirs:
        # Derive a per-class seed so adding a class never reshuffles the others.
        class_seed = seed + sum(class_dir.name.encode())
        partition = _partition(
            _list_images(class_dir, extensions), val_ratio, test_ratio, class_seed
        )
        for split in SPLITS:
            if not partition[split]:
                continue
            dest = output_dir / split / class_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for img_path in partition[split]:
                link_dataset_file(img_path, dest / img_path.name)

    return {split: output_dir / split for split in SPLITS}


# ---------------------------------------------------------------------------
# Per-task entry points (existing call signatures preserved)
# ---------------------------------------------------------------------------

def perform_auto_split(config, args):
    """Object-detection auto-split (YOLO layout: ``images`` + ``labels``).

    Splits ``dataset/{images,labels}`` into
    ``dataset/<output_dir>/{train,val,test}/{images,labels}`` and returns the
    three **images** directory paths, as the Ultralytics/RF-DETR wrappers
    expect. If ``auto_split`` is disabled, returns the split directory names
    from the config unchanged (legacy behaviour).
    """
    auto_split_config = config.get("auto_split", {}) or {}
    if not auto_split_config.get("enabled"):
        return (
            config.get(PATHS["training_conf_key"]),
            config.get(PATHS["validation_conf_key"]),
            config.get(PATHS["testing_conf_key"]),
        )

    project_root = Path(PATHS["data"]) / args.project_number / args.station_number
    dataset_root = project_root / "dataset"
    output_dir = project_root / auto_split_config.get("output_dir", "tmp_split")

    run = os.getenv("VISION_RUN_DIR")
    if run:
        output_dir = temporary_input_dir() / "split"
    result = split_paired_folders(
        dataset_root,
        output_dir,
        companion="labels",
        companion_for=lambda p: p.stem + ".txt",
        val_ratio=auto_split_config.get("val_split", 0.1),
        test_ratio=auto_split_config.get("test_split", 0.0),
        seed=auto_split_config.get("seed", 42),
    )
    if run:
        save_split(run, dataset_root, dataset_root, output_dir)
    return (
        str((result["train"] / "images").resolve()),
        str((result["val"] / "images").resolve()),
        str((result["test"] / "images").resolve()),
    )


def perform_classification_auto_split(cfg, project_number, station_number):
    """Classification auto-split (class-folder layout), stratified per class.

    Splits ``dataset/<class>/*`` into ``<output_dir>/{train,val,test}/<class>/``
    and returns the three split directory paths.
    """
    auto_cfg = cfg.get("auto_split", {}) or {}
    project_root = Path(PATHS["data"]) / project_number / station_number
    source_root = project_root / "dataset"
    if not source_root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {source_root}")

    output_dir = project_root / auto_cfg.get("output_dir", "tmp_split")
    run = os.getenv("VISION_RUN_DIR")
    if run:
        output_dir = temporary_input_dir() / "split"
    result = split_class_folders(
        source_root,
        output_dir,
        val_ratio=auto_cfg.get("val_split", 0.2),
        test_ratio=auto_cfg.get("test_split", 0.0),
        seed=auto_cfg.get("seed", 42),
    )
    if run:
        save_split(run, source_root, source_root, output_dir)
    return str(result["train"]), str(result["val"]), str(result["test"])


def perform_segmentation_auto_split(config, dataset_root):
    """Segmentation auto-split (``images`` + same-named ``masks``).

    Reads ``<dataset_root>/[source_dir/]{images,masks}`` and writes
    ``<dataset_root>/<output_dir>/{train,val,test}/{images,masks}``. Ratios
    come from ``config['split_ratios']`` (val/test; train is the remainder).

    Only ``.png`` files are split: the segmentation datamodule loads ``*.png``
    exclusively, so copying other formats would silently drop them from
    training.

    Returns:
        str | None: The split directory (the datamodule's ``splits_dir``), or
        ``None`` on error.
    """
    auto_split_cfg = config.get("auto_split", {}) or {}
    # source_dir is optional: empty/'.'/missing means the dataset root itself
    # (the project scaffold creates dataset/images + dataset/masks directly).
    source_folder = auto_split_cfg.get("source_dir") or ""
    if source_folder == ".":
        source_folder = ""
    output_folder = auto_split_cfg.get("output_dir")
    if not output_folder:
        print("Error: 'output_dir' must be defined in 'auto_split' config.")
        return None

    source_root = Path(dataset_root) / source_folder if source_folder else Path(dataset_root)
    if not (source_root / "images").is_dir():
        print(f"Error: Source images directory not found at {source_root / 'images'}")
        return None

    ratios = config.get("split_ratios", {}) or {}
    output_dir = Path(dataset_root) / output_folder
    run = os.getenv("VISION_RUN_DIR")
    if run:
        output_dir = temporary_input_dir() / "split"
    split_paired_folders(
        source_root,
        output_dir,
        companion="masks",
        companion_for=lambda p: p.name,
        val_ratio=ratios.get("val", 0.15),
        test_ratio=ratios.get("test", 0.0),
        seed=auto_split_cfg.get("seed", 42),
        extensions={".png"},
    )
    if run:
        save_split(run, Path(dataset_root), source_root, output_dir)
    return str(output_dir)
