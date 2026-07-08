"""Convert YOLO-format detection splits to the RF-DETR (Roboflow) COCO layout.

RF-DETR trains on the "roboflow" dataset layout: a root directory with
``train/``, ``valid/`` and ``test/`` subfolders, each holding the split's images
plus a single ``_annotations.coco.json``. The rest of vision-cli labels in YOLO
format (``dataset/labels/*.txt`` alongside ``dataset/images/*``), so this module
bridges the two.

The conversion is delegated to Roboflow's ``supervision`` (already a dependency
of ``rfdetr``): ``DetectionDataset.from_yolo(...).as_coco(...)`` per split. This
matches RF-DETR's own convention — ``supervision`` writes ``category_id =
class_index + 1`` (1-based COCO), and RF-DETR reports predictions back in that
same original category-id space, so ``test.py`` recovers the YOLO class by
subtracting 1. ``num_classes`` is derived by RF-DETR from ``len(categories)`` in
``train/_annotations.coco.json``; ``as_coco`` writes the full class table (from
``ds.classes``) into every split, even classes absent from that split.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import supervision as sv
import yaml


def _names_to_classes(names: dict) -> list[str]:
    """Return class names ordered by YOLO class index from a ``{id: name}`` map."""
    return [str(names[k]) for k in sorted(int(x) for x in names)]


def build_coco_dataset(splits: dict, names: dict, dest_root: Path) -> Path:
    """Materialise an RF-DETR (roboflow) COCO dataset under ``dest_root``.

    Args:
        splits: Maps a roboflow split name (``"train"``, ``"valid"``, ``"test"``)
            to a ``(images_dir, labels_dir)`` pair. ``labels_dir`` may be ``None``
            (all images treated as background). The ``train`` and ``valid``
            entries are required by RF-DETR; a missing or empty ``test`` split is
            mirrored from ``valid`` so the dataset stays self-consistent.
        names: YOLO ``{class_id: class_name}`` mapping.
        dest_root: Output directory (recreated fresh on each call).

    Returns:
        ``dest_root`` (the ``dataset_dir`` to pass to ``RFDETR.train``).
    """
    dest_root = Path(dest_root)
    if dest_root.exists():
        shutil.rmtree(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)

    classes = _names_to_classes(names)
    # supervision's from_yolo reads class names from a YOLO data.yaml.
    data_yaml = dest_root / "data.yaml"
    with open(data_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump({"nc": len(classes), "names": classes}, f, sort_keys=False)

    # Chain image/annotation ids across splits so they stay globally unique.
    next_img_id, next_ann_id = 1, 1
    for split_name, pair in splits.items():
        images_dir, labels_dir = pair
        if not images_dir:
            continue
        images_dir = Path(images_dir)
        if not images_dir.is_dir():
            continue
        # from_yolo tolerates a missing labels dir (images become background).
        labels_dir = str(labels_dir) if labels_dir else str(images_dir)

        dataset = sv.DetectionDataset.from_yolo(
            images_directory_path=str(images_dir),
            annotations_directory_path=labels_dir,
            data_yaml_path=str(data_yaml),
        )
        split_dir = dest_root / split_name
        next_img_id, next_ann_id = dataset.as_coco(
            images_directory_path=str(split_dir),
            annotations_path=str(split_dir / "_annotations.coco.json"),
            starting_image_id=next_img_id,
            starting_annotation_id=next_ann_id,
        )
        print(f"[COCO] {split_name}: {len(dataset)} immagini")

    data_yaml.unlink(missing_ok=True)

    # RF-DETR's roboflow loader references a test split; when absent, mirror valid
    # so downstream evaluation code always finds a valid COCO folder.
    test_dir = dest_root / "test"
    if not (test_dir / "_annotations.coco.json").exists():
        valid_dir = dest_root / "valid"
        if valid_dir.exists():
            if test_dir.exists():
                shutil.rmtree(test_dir)
            shutil.copytree(valid_dir, test_dir)
            print("[COCO] test: copiato da 'valid' (nessuno split di test).")

    return dest_root
