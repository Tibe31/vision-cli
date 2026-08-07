"""Dataset health checks — catch data problems *before* a training run.

A training that starts on a broken dataset wastes GPU time and, worse, can
succeed on garbage (e.g. labels with out-of-range class ids, un-normalised
boxes, images with no labels, masks that don't match their image). This module
validates a project's dataset for its task and returns a structured report of
blocking **errors** and non-blocking **warnings**.

Pure and dependency-light (stdlib only; Pillow is used *if present* to flag
corrupt images, otherwise that single check is skipped) so it runs in the
orchestration env and is trivially unit-testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}

# YOLO-format label tasks (dataset/images + dataset/labels). The two *_segmentation
# ones carry polygon labels; the others carry bounding boxes.
_YOLO_LABEL_TYPES = {
    "object_detection", "object_detection_rfdetr",
    "yolo_segmentation", "rfdetr_segmentation",
}
_YOLO_SEG_TYPES = {"yolo_segmentation", "rfdetr_segmentation"}

_MAX_LINE_ERRORS = 20  # cap noisy per-line error lists


@dataclass
class DatasetReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """True when there are no blocking errors (warnings are allowed)."""
        return not self.errors


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _list_images(directory) -> list:
    d = Path(directory)
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _sample(names, n: int = 3) -> str:
    names = list(names)
    shown = ", ".join(str(x) for x in names[:n])
    return shown + (" ..." if len(names) > n else "")


def _unreadable_images(images) -> list | None:
    """Return the names of images Pillow cannot decode, or None if Pillow is absent."""
    try:
        from PIL import Image
    except Exception:  # noqa: BLE001 — Pillow optional in the orchestration env
        return None
    bad = []
    for p in images:
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception:  # noqa: BLE001 — any decode failure = corrupt/unsupported
            bad.append(p.name)
    return bad


def _add_image_integrity(report: DatasetReport, images) -> None:
    unreadable = _unreadable_images(images)
    if unreadable is None:
        report.stats["corruption check"] = "skipped (Pillow not available)"
    elif unreadable:
        report.errors.append(
            f"{len(unreadable)} unreadable/corrupt images. E.g.: {_sample(unreadable)}")


def _cls_num_classes(config: dict):
    try:
        return int(config["model"]["num_classes"])
    except (KeyError, TypeError, ValueError):
        return None


def _yolo_num_classes(config: dict):
    names = config.get("names")
    if isinstance(names, dict):
        return len(names)
    if isinstance(names, (list, tuple)):
        return len(names)
    nc = config.get("nc")
    return nc if isinstance(nc, int) else None


def _validate_label_line(line: str, num_classes, segmentation: bool):
    """Return an error message for a bad YOLO label line, or None if it is valid."""
    parts = line.split()
    if not parts:
        return None
    try:
        cls = int(float(parts[0]))
    except ValueError:
        return "non-numeric class"
    if num_classes is not None and not (0 <= cls < num_classes):
        return f"class {cls} out of range [0,{num_classes - 1}]"
    try:
        vals = [float(x) for x in parts[1:]]
    except ValueError:
        return "non-numeric coordinates"
    if segmentation:
        if len(vals) < 6 or len(vals) % 2 != 0:
            return f"polygon with {len(vals)} coordinates (expected >=6 and even)"
    elif len(vals) != 4:
        return f"expected 4 values (cx cy w h), found {len(vals)}"
    if any(v < 0 or v > 1 for v in vals):
        return "coordinates not normalized to [0,1]"
    return None


# ---------------------------------------------------------------------------
# Per-task checkers
# ---------------------------------------------------------------------------

def check_yolo_dataset(images_dir, labels_dir, num_classes, segmentation: bool) -> DatasetReport:
    """Validate a YOLO-format dataset (``images`` + ``labels`` with .txt files)."""
    r = DatasetReport()
    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    if not images_dir.is_dir():
        r.errors.append(f"Images folder missing: {images_dir}")
        return r
    images = _list_images(images_dir)
    r.stats["images"] = len(images)
    r.stats["classes (config)"] = num_classes if num_classes is not None else "n/a"
    if not images:
        r.errors.append(f"No image in {images_dir}.")
    _add_image_integrity(r, images)

    if not labels_dir.is_dir():
        r.errors.append(f"Labels folder missing: {labels_dir}")
        return r
    label_files = sorted(labels_dir.glob("*.txt"))
    r.stats["labels"] = len(label_files)

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in label_files}
    missing = image_stems - label_stems
    orphan = label_stems - image_stems
    if missing:
        r.warnings.append(
            f"{len(missing)} images without a label (treated as background). E.g.: {_sample(missing)}")
    if orphan:
        r.warnings.append(
            f"{len(orphan)} labels without a matching image. E.g.: {_sample(orphan)}")

    bad_lines: list[str] = []
    empty = 0
    for lf in label_files:
        lines = [ln for ln in lf.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        if not lines:
            empty += 1
            continue
        for i, ln in enumerate(lines, 1):
            msg = _validate_label_line(ln, num_classes, segmentation)
            if msg:
                bad_lines.append(f"{lf.name}:{i} {msg}")
        if len(bad_lines) >= _MAX_LINE_ERRORS:
            break
    if empty:
        r.warnings.append(f"{empty} empty label files (images with no objects).")
    if bad_lines:
        r.errors.append(f"Invalid label lines ({len(bad_lines)}{'+' if len(bad_lines) >= _MAX_LINE_ERRORS else ''}):")
        r.errors.extend(f"  {b}" for b in bad_lines[:_MAX_LINE_ERRORS])
    return r


def check_classification_dataset(dataset_dir, num_classes) -> DatasetReport:
    """Validate a class-folder dataset (one sub-directory of images per class)."""
    r = DatasetReport()
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        r.errors.append(f"Dataset folder missing: {dataset_dir}")
        return r
    class_dirs = sorted(
        d for d in dataset_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".") and d.name != "tmp_split"
    )
    r.stats["classes (folders)"] = len(class_dirs)
    r.stats["classes (config)"] = num_classes if num_classes is not None else "n/a"
    if len(class_dirs) < 2:
        r.errors.append("Need at least 2 class folders in dataset/.")

    total = 0
    all_images: list = []
    for d in class_dirs:
        imgs = _list_images(d)
        total += len(imgs)
        all_images.extend(imgs)
        if not imgs:
            r.warnings.append(f"Class '{d.name}' has no images.")
    r.stats["total images"] = total
    _add_image_integrity(r, all_images)

    if num_classes is not None and class_dirs and num_classes != len(class_dirs):
        r.warnings.append(
            f"num_classes={num_classes} in config but {len(class_dirs)} class folders.")
    return r


def check_segmentation_dataset(images_dir, masks_dir) -> DatasetReport:
    """Validate a semantic-segmentation dataset (``images`` + same-named ``masks``)."""
    r = DatasetReport()
    images_dir, masks_dir = Path(images_dir), Path(masks_dir)
    if not images_dir.is_dir():
        r.errors.append(f"Images folder missing: {images_dir}")
        return r
    images = _list_images(images_dir)
    r.stats["images"] = len(images)
    if not images:
        r.errors.append(f"No image in {images_dir}.")
    _add_image_integrity(r, images)

    non_png = [p.name for p in images if p.suffix.lower() != ".png"]
    if non_png:
        r.warnings.append(
            f"{len(non_png)} non-PNG images: the datamodule loads only .png, "
            f"they would be ignored. E.g.: {_sample(non_png)}")

    if not masks_dir.is_dir():
        r.errors.append(f"Masks folder missing: {masks_dir}")
        return r
    mask_names = {p.name for p in _list_images(masks_dir)}
    r.stats["masks"] = len(mask_names)
    missing = [p.name for p in images if p.name not in mask_names]
    if missing:
        r.warnings.append(
            f"{len(missing)} images without a mask (treated as empty). E.g.: {_sample(missing)}")
    image_names = {p.name for p in images}
    orphan = [m for m in mask_names if m not in image_names]
    if orphan:
        r.warnings.append(f"{len(orphan)} masks without an image. E.g.: {_sample(orphan)}")
    return r


def check_anomaly_dataset(dataset_dir) -> DatasetReport:
    """Validate an anomaly-detection layout (``train`` normals, optional abnormal/test)."""
    r = DatasetReport()
    dataset_dir = Path(dataset_dir)
    train_imgs = _list_images(dataset_dir / "train")
    if not train_imgs:
        r.errors.append(f"'train' folder (normal images) missing or empty: {dataset_dir / 'train'}")
    else:
        r.stats["train (normal)"] = len(train_imgs)
        _add_image_integrity(r, train_imgs)
    for sub in ("abnormal", "test"):
        imgs = _list_images(dataset_dir / sub)
        if imgs:
            r.stats[sub] = len(imgs)
    return r


def check_dataset(model_type: str, project_dir, config: dict) -> DatasetReport:
    """Dispatch to the right checker for ``model_type``. ``config`` is the parsed config.yaml."""
    dataset = Path(project_dir) / "dataset"
    config = config or {}
    if model_type == "classification":
        return check_classification_dataset(dataset, _cls_num_classes(config))
    if model_type == "segmentation":
        return check_segmentation_dataset(dataset / "images", dataset / "masks")
    if model_type in _YOLO_LABEL_TYPES:
        return check_yolo_dataset(
            dataset / "images", dataset / "labels",
            _yolo_num_classes(config), model_type in _YOLO_SEG_TYPES)
    if model_type == "anomaly_detection":
        return check_anomaly_dataset(dataset)
    r = DatasetReport()
    r.warnings.append(f"No dataset check defined for type '{model_type}'.")
    return r


def render(report: DatasetReport, title: str) -> str:
    """Render a report as a human-readable block."""
    bar = "=" * 47
    lines = [bar, f" Health check dataset - {title}", bar]
    for key, value in report.stats.items():
        lines.append(f"  {key}: {value}")
    if report.errors:
        lines.append(f"\n[ERRORS] {len(report.errors)}:")
        lines += [f"  - {e}" for e in report.errors]
    if report.warnings:
        lines.append(f"\n[WARNINGS] {len(report.warnings)}:")
        lines += [f"  - {w}" for w in report.warnings]
    lines.append("")
    if not report.errors and not report.warnings:
        lines.append("OK: no issues found.")
    elif report.ok:
        lines.append("No blocking errors (warnings only).")
    else:
        lines.append("Blocking errors present: fix them before training.")
    lines.append(bar)
    return "\n".join(lines)
