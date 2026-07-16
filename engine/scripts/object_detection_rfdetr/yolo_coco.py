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

# RF-DETR variant aliases (config ``model`` string -> rfdetr class name), shared
# by train/test/evaluate. ``*_seg_*`` entries pick the instance-segmentation
# variants (RFDETRSeg*), which train on the same COCO the converter produces —
# supervision automatically writes a ``segmentation`` field when the YOLO labels
# are polygons, so no dataset-format change is needed for segmentation.
VARIANT_ALIASES = {
    "rfdetr_nano": "RFDETRNano", "nano": "RFDETRNano",
    "rfdetr_small": "RFDETRSmall", "small": "RFDETRSmall",
    "rfdetr_medium": "RFDETRMedium", "medium": "RFDETRMedium",
    "rfdetr_large": "RFDETRLarge", "large": "RFDETRLarge",
    "rfdetr_seg_nano": "RFDETRSegNano", "seg_nano": "RFDETRSegNano",
    "rfdetr_seg_small": "RFDETRSegSmall", "seg_small": "RFDETRSegSmall",
    "rfdetr_seg_medium": "RFDETRSegMedium", "seg_medium": "RFDETRSegMedium",
    "rfdetr_seg_large": "RFDETRSegLarge", "seg_large": "RFDETRSegLarge",
}


def is_segmentation(model_name) -> bool:
    """True if the config ``model`` string selects a segmentation variant."""
    return "seg" in str(model_name).strip().lower()


def resolve_variant_class_name(model_name, default="rfdetr_small") -> str:
    """Map a config ``model`` string to an rfdetr class name (or the default)."""
    key = str(model_name).strip().lower()
    return VARIANT_ALIASES.get(key, VARIANT_ALIASES[default])


def _names_to_classes(names) -> list[str]:
    """Return class names in YOLO class-index order.

    Accepts either YAML form of ``names``: a ``{class_id: name}`` mapping (keys
    ordered numerically, tolerating int or str keys) or a plain ``[name0, name1,
    ...]`` list (already in index order). Names are human-readable labels only —
    the YOLO ``.txt`` files always carry the integer class id, never the string.
    """
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda k: int(k))]
    return [str(n) for n in names]


def _write_data_yaml(classes: list[str], path: Path) -> None:
    """Write a minimal YOLO data.yaml (nc + names) for ``from_yolo`` to read."""
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"nc": len(classes), "names": classes}, f, sort_keys=False)


def export_coco(images_dir, labels_dir, names: dict, out_dir) -> tuple[Path, int]:
    """Export a single YOLO-labelled dataset to a flat COCO folder.

    Produces ``out_dir/`` containing the images plus one ``_annotations.coco.json``
    (the standard single-folder COCO layout, directly loadable by Roboflow /
    RF-DETR). Unlike :func:`build_coco_dataset` this does not split — it is the
    ``export-dataset --format coco`` deliverable for the whole labelled set.

    Args:
        images_dir: Directory of images.
        labels_dir: Directory of YOLO ``.txt`` labels (``None`` -> all background).
        names: YOLO ``{class_id: class_name}`` mapping.
        out_dir: Output directory (recreated fresh).

    Returns:
        ``(out_dir, num_images)``.
    """
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    classes = _names_to_classes(names)
    data_yaml = out_dir / "data.yaml"
    _write_data_yaml(classes, data_yaml)

    images_dir = str(images_dir)
    labels_dir = str(labels_dir) if labels_dir and Path(labels_dir).is_dir() else images_dir
    dataset = sv.DetectionDataset.from_yolo(
        images_directory_path=images_dir,
        annotations_directory_path=labels_dir,
        data_yaml_path=str(data_yaml),
    )
    dataset.as_coco(
        images_directory_path=str(out_dir),
        annotations_path=str(out_dir / "_annotations.coco.json"),
    )
    data_yaml.unlink(missing_ok=True)
    return out_dir, len(dataset)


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
    _write_data_yaml(classes, data_yaml)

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
