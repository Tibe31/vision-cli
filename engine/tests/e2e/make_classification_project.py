"""Generate a tiny synthetic classification project for the e2e smoke test.

Creates a complete, self-contained project (dataset + config.yaml +
ml_pipeline.yaml) under the platform's data root, so the real CLI can drive a
full non-interactive train + test cycle on it::

    uv run --project engine/envs/classification python \
        engine/tests/e2e/make_classification_project.py <commessa> <modello>
    uv run --project engine python engine/scripts/cli.py train <commessa> <modello>
    uv run --project engine python engine/scripts/cli.py test  <commessa> <modello> --conf-thres 0.5

Two visually distinct classes (blue circles vs orange squares), 64x64, so one
CPU epoch is enough for the pipeline to run end to end in seconds. Runs in the
``classification`` env (needs Pillow + PyYAML).
"""

import argparse
import os
import random
import sys
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

# Ensure the shared scripts/ directory is importable (config_paths).
scripts_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "scripts")
)
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import PATHS  # noqa: E402

IMAGES_PER_CLASS = 10
SIZE = 64


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic classification project.")
    parser.add_argument("commessa", help="Project number (e.g. e2esmoke)")
    parser.add_argument("modello", help="Station/model name (e.g. st1)")
    args = parser.parse_args()

    random.seed(0)
    root = Path(PATHS["data"]) / args.commessa / args.modello

    for cls, color in (("0", (40, 40, 200)), ("1", (200, 160, 40))):
        class_dir = root / "dataset" / cls
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(IMAGES_PER_CLASS):
            im = Image.new("RGB", (SIZE, SIZE), (20, 20, 20))
            draw = ImageDraw.Draw(im)
            x, y = random.randint(5, 30), random.randint(5, 30)
            if cls == "0":
                draw.ellipse([x, y, x + 25, y + 25], fill=color)
            else:
                draw.rectangle([x, y, x + 25, y + 25], fill=color)
            im.save(class_dir / f"{cls}_{i:02d}.png")

    config = {
        "batch_size": 4,
        "num_workers": 0,  # CI runners: keep the loader single-process
        "epochs": 1,
        "lr": 0.001,
        "use_pretrained_model": False,
        "model": {
            "num_classes": 2,
            "class_names": ["0", "1"],
            "input_shape": [SIZE, SIZE, 3],
            "dropout": 0.2,
            "gaussian_noise": 0.0,
        },
        "class_weights": {"enabled": True},
        "test": {"threshold": 0.5, "mode": "standard"},
        "show_augmentations": False,
        "augmentation": {"train": {"horizontal_flip": True}},
        "auto_split": {"enabled": True, "output_dir": "tmp_split",
                       "val_split": 0.2, "test_split": 0.0},
    }
    with open(root / "config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    ml_pipeline = {
        "project_name": args.commessa,
        "models": [{
            "model": args.modello,
            "type": "classification",
            "framework": "pytorch",
            "config_file": f"{args.commessa}/{args.modello}/config.yaml",
        }],
    }
    with open(root.parent / "ml_pipeline.yaml", "w") as f:
        yaml.safe_dump(ml_pipeline, f, sort_keys=False)

    print(f"Synthetic classification project ready: {root}")


if __name__ == "__main__":
    main()
