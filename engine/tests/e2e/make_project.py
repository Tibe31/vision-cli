"""Generate a tiny synthetic project for the e2e smoke test, for any task type.

Creates a complete, self-contained project so the real CLI can drive a full
non-interactive cycle on it::

    uv run --project engine/envs/<env> python engine/tests/e2e/make_project.py \
        <model_type> <commessa> <modello>
    uv run --project engine python engine/scripts/cli.py train <commessa> <modello>
    uv run --project engine python engine/scripts/cli.py test  <commessa> <modello>

The project is scaffolded through ``create_project.scaffold_project`` — the same
code path as ``vision new`` — so the templates and the ml_pipeline registration
are exercised too; only then is the config patched with CI-friendly values (one
epoch, tiny images, no dataloader workers) and the synthetic dataset written.

Shapes are deliberately trivial and high-contrast: the point is to prove the
pipeline runs end to end (train → metrics → export → inference), not to learn
anything. Every task type in ``backends.REGISTRY`` is supported.
"""

import argparse
import os
import random
import sys
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

# Ensure the shared scripts/ directory is importable (config_paths, create_project).
scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

import create_project  # noqa: E402
from config_paths import PATHS  # noqa: E402

SIZE = 64            # image side for everything except anomaly detection
ANOMALY_SIZE = 256   # anomalib's resnet18 backbone wants a bit more room
N_IMAGES = 10

YOLO_TYPES = {"object_detection", "object_detection_rfdetr"}
YOLO_SEG_TYPES = {"yolo_segmentation", "rfdetr_segmentation"}


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------

def _shape_box(rng):
    """Return a (x0, y0, x1, y1) box well inside the image."""
    x0, y0 = rng.randint(6, 26), rng.randint(6, 26)
    return x0, y0, x0 + 24, y0 + 24


def _canvas(size=SIZE):
    return Image.new("RGB", (size, size), (20, 20, 20))


def gen_classification(root: Path, rng) -> None:
    """dataset/<class>/*.png — two visually distinct classes."""
    for cls, color in (("0", (40, 40, 200)), ("1", (200, 160, 40))):
        d = root / "dataset" / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(N_IMAGES):
            im = _canvas()
            draw = ImageDraw.Draw(im)
            box = _shape_box(rng)
            (draw.ellipse if cls == "0" else draw.rectangle)(box, fill=color)
            im.save(d / f"{cls}_{i:02d}.png")


def gen_yolo(root: Path, rng, segmentation: bool) -> None:
    """dataset/{images,labels} — YOLO boxes, or polygons for the -seg tasks."""
    images, labels = root / "dataset" / "images", root / "dataset" / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    for i in range(N_IMAGES):
        im = _canvas()
        x0, y0, x1, y1 = _shape_box(rng)
        ImageDraw.Draw(im).rectangle([x0, y0, x1, y1], fill=(200, 60, 60))
        im.save(images / f"img_{i:02d}.png")
        if segmentation:  # class + normalised polygon (the rectangle's corners)
            pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            coords = " ".join(f"{x / SIZE:.6f} {y / SIZE:.6f}" for x, y in pts)
            line = f"0 {coords}"
        else:             # class + normalised cx cy w h
            cx, cy = (x0 + x1) / 2 / SIZE, (y0 + y1) / 2 / SIZE
            w, h = (x1 - x0) / SIZE, (y1 - y0) / SIZE
            line = f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
        (labels / f"img_{i:02d}.txt").write_text(line + "\n", encoding="utf-8")


def gen_masks(root: Path, rng) -> None:
    """dataset/{images,masks} — raster masks with the same filename (PNG only)."""
    images, masks = root / "dataset" / "images", root / "dataset" / "masks"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    for i in range(N_IMAGES):
        im, mask = _canvas(), Image.new("L", (SIZE, SIZE), 0)
        box = _shape_box(rng)
        ImageDraw.Draw(im).rectangle(box, fill=(200, 60, 60))
        ImageDraw.Draw(mask).rectangle(box, fill=255)
        im.save(images / f"img_{i:02d}.png")
        mask.save(masks / f"img_{i:02d}.png")


def gen_anomaly(root: Path, rng) -> None:
    """dataset/{train,abnormal,test} — normals plus a bright defect blob."""
    def write(folder: str, count: int, defect: bool) -> None:
        d = root / "dataset" / folder
        d.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            im = _canvas(ANOMALY_SIZE)
            draw = ImageDraw.Draw(im)
            draw.rectangle([60, 60, 195, 195], fill=(70, 90, 140))
            if defect:
                x, y = rng.randint(80, 160), rng.randint(80, 160)
                draw.ellipse([x, y, x + 30, y + 30], fill=(240, 230, 60))
            im.save(d / f"{folder}_{i:02d}.png")

    write("train", N_IMAGES, defect=False)    # normals only (anomalib trains on these)
    write("test", 4, defect=False)            # normal test images
    write("abnormal", 4, defect=True)         # defective test images


# ---------------------------------------------------------------------------
# CI-friendly config overrides (applied on top of the real template)
# ---------------------------------------------------------------------------

def _fast_config(model_type: str, config: dict) -> dict:
    """Shrink the scaffolded config so one CPU epoch runs in seconds."""
    auto_split = {"enabled": True, "output_dir": "tmp_split",
                  "val_split": 0.3, "test_split": 0.0}

    if model_type == "classification":
        config["epochs"] = 1
        config["batch_size"] = 4
        config["num_workers"] = 0
        config["show_augmentations"] = False
        config["model"]["input_shape"] = [SIZE, SIZE, 3]
        config["auto_split"] = auto_split
    elif model_type in YOLO_TYPES | YOLO_SEG_TYPES and "rfdetr" not in model_type:
        config["model"] = "yolo11n-seg" if model_type in YOLO_SEG_TYPES else "yolo11n"
        config["img"] = SIZE
        config.pop("imgsz", None)
        config["batch"] = 2
        config["epochs"] = 1
        config["auto_split"] = auto_split
    elif "rfdetr" in model_type:
        config["model"] = ("rfdetr_seg_nano" if model_type in YOLO_SEG_TYPES
                           else "rfdetr_nano")
        # Divisible by patch_size * num_windows for both the detection (32) and
        # segmentation (12/24) variants.
        config["resolution"] = 384
        config["epochs"] = 1
        config["batch_size"] = 1
        config["grad_accum_steps"] = 1
        config["auto_split"] = {**auto_split, "source_dir": ""}
    elif model_type == "segmentation":
        config["model"]["input_size"] = [SIZE, SIZE]
        config["training"].update({"epochs": 1, "batch_size": 1, "num_workers": 0})
        config["split_ratios"] = {"train": 0.7, "val": 0.3, "test": 0.0}
        config["show_augmentation_samples"] = False
        config["auto_split"] = {"enabled": True, "source_dir": "", "output_dir": "tmp_split"}
    elif model_type == "anomaly_detection":
        config["dataset"].update({
            "image_size": ANOMALY_SIZE, "train_batch_size": 2,
            "test_batch_size": 2, "num_workers": 0,
        })
        config["trainer"]["max_epochs"] = 1
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a synthetic e2e project.")
    parser.add_argument("model_type", choices=create_project.ALGORITHMS)
    parser.add_argument("commessa", help="Project number (e.g. e2esmoke)")
    parser.add_argument("modello", help="Station/model name (e.g. st1)")
    parser.add_argument("--rfdetr-atto", action="store_true", help="Use Atto for RF-DETR detection.")
    args = parser.parse_args()
    if args.rfdetr_atto and args.model_type != "object_detection_rfdetr":
        parser.error("--rfdetr-atto requires object_detection_rfdetr.")

    rng = random.Random(0)
    root = Path(PATHS["data"]) / args.commessa / args.modello

    # Scaffold through the real code path (templates + ml_pipeline registration).
    cls_args = ({"num_classes": 2, "class_names": ["0", "1"]}
                if args.model_type == "classification" else {})
    for line in create_project.scaffold_project(args.commessa, args.modello,
                                                args.model_type, **cls_args):
        print(line)

    cfg_path = root / "config.yaml"
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    config = _fast_config(args.model_type, config)
    if args.rfdetr_atto:
        config["model"] = "rfdetr_atto"
        config.pop("resolution", None)  # Keep Atto's native resolution for compact export.
    cfg_path.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )

    if args.model_type == "classification":
        gen_classification(root, rng)
    elif args.model_type == "segmentation":
        gen_masks(root, rng)
    elif args.model_type == "anomaly_detection":
        gen_anomaly(root, rng)
    else:
        gen_yolo(root, rng, segmentation=args.model_type in YOLO_SEG_TYPES)

    print(f"Synthetic {args.model_type} project ready: {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
