"""Convert YOLO-format detection splits to the RF-DETR (Roboflow) COCO layout.

RF-DETR trains on the "roboflow" dataset layout: a root directory with
``train/``, ``valid/`` and ``test/`` subfolders, each holding the split's images
plus a single ``_annotations.coco.json``. The rest of vision-cli labels in YOLO
format (``dataset/labels/*.txt`` alongside ``dataset/images/*``), so this module
bridges the two: given per-split ``(images_dir, labels_dir)`` pairs and the class
names, it materialises a ready-to-train COCO dataset.

Category ids are ``yolo_class_id + 1`` (COCO is conventionally 1-based, id 0 is
avoided). RF-DETR builds its dataset with ``remap_category_ids=True`` (sorted
category ids -> contiguous 0-based training labels), but its ``predict`` reports
detections back in the *original* category-id space — i.e. ``yolo_class + 1``.
``test.py`` therefore subtracts 1 to recover the YOLO class. ``num_classes`` is
derived by RF-DETR from ``len(categories)`` in ``train/_annotations.coco.json``,
so every split writes the full category table (all classes), even classes absent
from that split.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff"}


def _coco_categories(names: dict) -> list[dict]:
    """Build the COCO ``categories`` table from a YOLO ``{id: name}`` mapping."""
    categories = []
    for class_id in sorted(int(k) for k in names):
        categories.append(
            {"id": class_id + 1, "name": str(names[class_id]), "supercategory": "none"}
        )
    return categories


def _yolo_line_to_bbox(parts: list[str], width: int, height: int):
    """Convert one YOLO label line to an absolute COCO ``[x, y, w, h]`` bbox.

    Returns ``(category_index, [x, y, w, h])`` or ``None`` if the line is malformed.
    """
    if len(parts) < 5:
        return None
    try:
        cls = int(float(parts[0]))
        cx, cy, bw, bh = (float(p) for p in parts[1:5])
    except ValueError:
        return None
    abs_w = bw * width
    abs_h = bh * height
    x = (cx - bw / 2) * width
    y = (cy - bh / 2) * height
    # Clamp to the image bounds; degenerate boxes are dropped by the caller.
    x = max(0.0, min(x, width))
    y = max(0.0, min(y, height))
    abs_w = max(0.0, min(abs_w, width - x))
    abs_h = max(0.0, min(abs_h, height - y))
    return cls, [x, y, abs_w, abs_h]


def _convert_split(images_dir: Path, labels_dir: Path | None, names: dict,
                   dest_split: Path) -> tuple[int, int]:
    """Copy one split's images into ``dest_split`` and write its COCO annotations.

    Returns ``(num_images, num_annotations)``.
    """
    dest_split.mkdir(parents=True, exist_ok=True)
    images: list[dict] = []
    annotations: list[dict] = []
    img_id = 0
    ann_id = 0

    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    for img_path in image_files:
        try:
            with Image.open(img_path) as im:
                width, height = im.size
        except OSError:
            print(f"[WARN] Immagine illeggibile, saltata: {img_path}")
            continue

        img_id += 1
        shutil.copy(img_path, dest_split / img_path.name)
        images.append(
            {"id": img_id, "file_name": img_path.name, "width": width, "height": height}
        )

        label_path = (labels_dir / f"{img_path.stem}.txt") if labels_dir else None
        if not (label_path and label_path.exists()):
            continue  # negative / background image — no annotations
        with open(label_path, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                parsed = _yolo_line_to_bbox(parts, width, height)
                if parsed is None:
                    continue
                cls, bbox = parsed
                if bbox[2] <= 0 or bbox[3] <= 0:
                    continue
                ann_id += 1
                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls + 1,
                    "bbox": [round(v, 2) for v in bbox],
                    "area": round(bbox[2] * bbox[3], 2),
                    "iscrowd": 0,
                    "segmentation": [],
                })

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": _coco_categories(names),
    }
    with open(dest_split / "_annotations.coco.json", "w", encoding="utf-8") as f:
        json.dump(coco, f)
    return len(images), len(annotations)


def build_coco_dataset(splits: dict, names: dict, dest_root: Path) -> Path:
    """Materialise an RF-DETR (roboflow) COCO dataset under ``dest_root``.

    Args:
        splits: Maps a roboflow split name (``"train"``, ``"valid"``, ``"test"``)
            to a ``(images_dir, labels_dir)`` pair. ``labels_dir`` may be ``None``.
            The ``train`` and ``valid`` entries are required by RF-DETR; a missing
            or empty ``test`` split is mirrored from ``valid`` so the dataset stays
            self-consistent.
        names: YOLO ``{class_id: class_name}`` mapping.
        dest_root: Output directory (recreated fresh on each call).

    Returns:
        ``dest_root`` (the ``dataset_dir`` to pass to ``RFDETR.train``).
    """
    dest_root = Path(dest_root)
    if dest_root.exists():
        shutil.rmtree(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)

    counts: dict[str, tuple[int, int]] = {}
    for split_name, pair in splits.items():
        images_dir, labels_dir = pair
        if not images_dir:
            continue
        images_dir = Path(images_dir)
        if not images_dir.is_dir():
            continue
        labels_dir = Path(labels_dir) if labels_dir else None
        n_img, n_ann = _convert_split(images_dir, labels_dir, names, dest_root / split_name)
        counts[split_name] = (n_img, n_ann)
        print(f"[COCO] {split_name}: {n_img} immagini, {n_ann} annotazioni")

    # RF-DETR's roboflow loader references a test split; when absent, mirror valid
    # so downstream evaluation code always finds a valid COCO folder.
    test_dir = dest_root / "test"
    if not test_dir.exists() or not (test_dir / "_annotations.coco.json").exists():
        valid_dir = dest_root / "valid"
        if valid_dir.exists():
            if test_dir.exists():
                shutil.rmtree(test_dir)
            shutil.copytree(valid_dir, test_dir)
            print("[COCO] test: copiato da 'valid' (nessuno split di test).")

    return dest_root
