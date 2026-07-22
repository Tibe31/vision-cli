"""Convert raster segmentation masks to YOLO-segmentation polygon labels.

A PyTorch *semantic*-segmentation project stores annotations as grayscale raster
masks (``dataset/masks/``), one per image: ``0`` = background, non-zero =
foreground. *Instance* segmentation (YOLO / RF-DETR) instead wants polygon
labels in ``dataset/labels/`` — one line per instance,
``<class> x1 y1 x2 y2 ...`` (coordinates normalised to [0, 1]).

This module bridges the two so a semantic-seg dataset can be reused for instance
segmentation (e.g. to ``compare`` ``yolo_segmentation`` vs ``rfdetr_segmentation``
on it). Each connected component of a class becomes one instance/polygon,
mirroring the YOLO-seg label format the RF-DETR/Ultralytics wrappers already
read and write.

Class handling:
- default (**binary**): every pixel ``> threshold`` is foreground -> class 0.
  Right for the common single-class mask ({0, 255}).
- **multi-class**: pass ``class_values=[v1, v2, ...]``; pixels equal to ``v1``
  become class 0, ``v2`` -> class 1, ... (a label-mask palette).

Runs in the ``segmentation`` env (it provides ``opencv``/``numpy``/``PIL``).
Heavy imports are done lazily so the pure class-splitting logic stays importable
in the lightweight tests env.

Usage::

    python mask_to_polygon.py <commessa> <modello> [--out DIR]
        [--class-values 1,2,3] [--threshold 127] [--min-area 10] [--epsilon 0.0]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure the shared scripts/ directory is importable (config_paths).
scripts_dir = os.path.abspath(os.path.dirname(__file__))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def class_binary_masks(mask, class_values=None, threshold: int = 127):
    """Split a grayscale mask into ``(yolo_class, binary_mask)`` pairs.

    Pure numpy. With ``class_values`` given, pixels equal to each value map to a
    0-based class in list order (a label-mask palette); otherwise binary mode
    (pixel ``> threshold`` -> class 0). Returns only classes that are present.
    """
    import numpy as np

    mask = np.asarray(mask)
    if class_values:
        pairs = [(i, mask == v) for i, v in enumerate(class_values)]
    else:
        pairs = [(0, mask > threshold)]
    return [(cls, bm) for cls, bm in pairs if bool(bm.any())]


def _polygons_from_binary(bin_mask, min_area: float = 10.0, epsilon_frac: float = 0.0):
    """Return normalised polygons (flat ``[x1, y1, x2, y2, ...]``) for one class.

    One polygon per external connected component (holes are ignored, as YOLO-seg
    has no hole concept). Components below ``min_area`` pixels are dropped as
    noise; ``epsilon_frac`` > 0 simplifies each contour (fraction of perimeter).
    """
    import cv2

    h, w = bin_mask.shape[:2]
    contours, _ = cv2.findContours(
        bin_mask.astype("uint8") * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polys = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        if epsilon_frac > 0:
            cnt = cv2.approxPolyDP(cnt, epsilon_frac * cv2.arcLength(cnt, True), True)
        poly = cnt.reshape(-1, 2)
        if len(poly) < 3:  # need at least a triangle
            continue
        flat = []
        for x, y in poly:
            flat.append(x / w)
            flat.append(y / h)
        polys.append(flat)
    return polys


def mask_to_yolo_lines(mask, class_values=None, threshold: int = 127,
                       min_area: float = 10.0, epsilon_frac: float = 0.0) -> list[str]:
    """Convert one grayscale mask to YOLO-seg polygon label lines."""
    lines = []
    for cls, bin_mask in class_binary_masks(mask, class_values, threshold):
        for poly in _polygons_from_binary(bin_mask, min_area, epsilon_frac):
            coords = " ".join(f"{c:.6f}" for c in poly)
            lines.append(f"{cls} {coords}")
    return lines


def _find_mask_for(image_path: Path, masks_dir: Path):
    """Find the mask matching an image by stem (any supported extension)."""
    for ext in IMG_EXTS:
        cand = masks_dir / f"{image_path.stem}{ext}"
        if cand.exists():
            return cand
    return None


def convert_dataset(images_dir, masks_dir, labels_dir, class_values=None,
                    threshold: int = 127, min_area: float = 10.0,
                    epsilon_frac: float = 0.0) -> dict:
    """Convert every image/mask pair to a YOLO-seg ``.txt`` label. Returns stats.

    Every image gets a label file (an image without a mask, or with an empty
    mask, yields an empty ``.txt`` — a valid negative sample). Returns a dict
    with ``images``, ``written``, ``polygons`` and ``empty`` counts.
    """
    import numpy as np
    from PIL import Image

    images_dir, masks_dir, labels_dir = Path(images_dir), Path(masks_dir), Path(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)

    images = [p for p in sorted(images_dir.iterdir())
              if p.suffix.lower() in IMG_EXTS] if images_dir.is_dir() else []
    written = polygons = empty = 0
    for img in images:
        mask_path = _find_mask_for(img, masks_dir)
        if mask_path is None:
            lines = []  # no mask -> negative sample -> empty label
        else:
            mask = np.array(Image.open(mask_path).convert("L"))
            lines = mask_to_yolo_lines(mask, class_values, threshold, min_area, epsilon_frac)
        (labels_dir / f"{img.stem}.txt").write_text(
            ("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        written += 1
        polygons += len(lines)
        if not lines:
            empty += 1
    return {"images": len(images), "written": written, "polygons": polygons, "empty": empty}


def get_parser() -> argparse.ArgumentParser:
    """Return the CLI argument parser."""
    p = argparse.ArgumentParser(
        description="Convert raster segmentation masks to YOLO-seg polygon labels.")
    p.add_argument("commessa", help="Project number (e.g. 1722)")
    p.add_argument("modello", help="Station/model name (e.g. st1-seg)")
    p.add_argument("--out", default=None,
                   help="Output labels dir (default: <project>/dataset/labels).")
    p.add_argument("--class-values", default=None,
                   help="Comma-separated mask pixel values -> classes 0,1,... "
                        "(multi-class palette). Default: binary (non-zero -> class 0).")
    p.add_argument("--threshold", type=int, default=127,
                   help="Binary-mode foreground threshold (default: 127).")
    p.add_argument("--min-area", type=float, default=10.0,
                   help="Drop components smaller than this many pixels (default: 10).")
    p.add_argument("--epsilon", type=float, default=0.0,
                   help="Polygon simplification as a fraction of the perimeter "
                        "(0 = off; try 0.001-0.005 to shrink label files).")
    return p


def main(args: argparse.Namespace) -> int:
    """Resolve the project's dataset paths and convert masks -> polygon labels."""
    from config_paths import PATHS

    dataset_root = Path(PATHS["data"]) / args.commessa / args.modello / "dataset"
    images_dir = dataset_root / "images"
    masks_dir = dataset_root / "masks"
    labels_dir = Path(args.out) if args.out else dataset_root / "labels"

    if not images_dir.is_dir():
        print(f"[ERRORE] Cartella immagini non trovata: {images_dir}", file=sys.stderr)
        return 1
    if not masks_dir.is_dir():
        print(f"[ERRORE] Cartella maschere non trovata: {masks_dir}\n"
              "  Questo comando converte le maschere raster (progetto 'segmentation') "
              "in label a poligoni.", file=sys.stderr)
        return 1

    class_values = ([int(v) for v in args.class_values.split(",")]
                    if args.class_values else None)
    mode = ("multi-classe " + str(class_values)) if class_values else "binaria (non-zero -> classe 0)"
    print(f"[CONVERT] {masks_dir}  ->  {labels_dir}  (modalità: {mode})")

    stats = convert_dataset(images_dir, masks_dir, labels_dir, class_values,
                            args.threshold, args.min_area, args.epsilon)
    print(f"[OK] {stats['written']} label scritte ({stats['polygons']} poligoni, "
          f"{stats['empty']} vuote/negativi) su {stats['images']} immagini.")
    print(f"  Ora '{labels_dir.parent.name}/{{images,labels}}' è un dataset YOLO-seg: "
          "copialo in un progetto yolo_segmentation o rfdetr_segmentation per il train/compare.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(get_parser().parse_args()))
