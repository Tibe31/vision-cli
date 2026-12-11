"""Object-detection / YOLO-segmentation quantitative evaluation (Ultralytics).

Runs the official Ultralytics validation (``YOLO.val``) on a labelled YOLO
split (``images``+``labels``) and reports mAP50, mAP50-95, precision and
recall — box metrics always, mask metrics too for ``-seg`` models. Results are
printed and saved to ``artifacts/<commessa>/<modello>/metrics/metrics.json``.

Non-interactive by design: with no ``--model-path`` the newest ``best.pt`` is
used.

Usage::

    python evaluate.py <commessa> <modello> [--split val] [--model-path P] [--device cpu]
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import yaml
from config_paths import PATHS, project_artifacts_path, project_config_path
from eval_utils import newest_file, resolve_split_dir, save_report
from inference_timing import InferenceTimings
from split_storage import run_split_dir

# No runtime auto-install (see train.py); everything needed is pinned.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO  # noqa: E402


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a YOLO checkpoint (Ultralytics val).")
    parser.add_argument("commessa", help="Project number (e.g. 1230)")
    parser.add_argument("modello", help="Station/model name (e.g. st1)")
    parser.add_argument("--split", default="val", help="Labelled split to evaluate (default: val)")
    parser.add_argument("--model-path", default=None, help="Checkpoint (.pt); default: newest best.pt.")
    parser.add_argument("--device", default=None, help="cuda device, e.g. 0 or cpu")
    return parser


def main() -> int:
    args = get_parser().parse_args()
    data_root = Path(PATHS["data"]) / args.commessa / args.modello
    artifacts_root = project_artifacts_path(args.commessa, args.modello)

    with open(project_config_path(args.commessa, args.modello)) as f:
        config = yaml.safe_load(f) or {}

    candidates = [run_split_dir(data_root, artifacts_root) / args.split] if os.getenv("VISION_RUN_DIR") else [
        data_root / "tmp_split" / args.split,
        data_root / "dataset" / args.split,
    ]
    split_dir = resolve_split_dir(candidates)
    if split_dir is None or not (split_dir / "images").is_dir():
        print(f"[ERROR] No labelled split '{args.split}' with images/labels found "
              f"(looked in tmp_split and dataset). Run a training with auto_split first.")
        return 1

    weights = args.model_path or newest_file(
        artifacts_root / "models", ["**/best.pt", "**/*.pt"]
    )
    if not weights or not os.path.exists(weights):
        print("[ERROR] No .pt checkpoint found: train the model or pass --model-path.")
        return 1
    print(f"[INFO] Checkpoint: {weights}\n[INFO] Split: {split_dir}")

    # Ultralytics reads the dataset from a data.yaml; point train and val to
    # the same split (train is unused by val but the key must exist).
    images_dir = str((split_dir / "images").resolve())
    data = {"path": "", "train": images_dir, "val": images_dir,
            "names": config.get("names", {0: "oggetto"})}
    fd, data_yaml = tempfile.mkstemp(suffix="_eval_data.yaml")
    os.close(fd)
    with open(data_yaml, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    val_kwargs = dict(data=data_yaml, split="val", plots=False, verbose=False,
                      project=str(artifacts_root / "metrics"), name="val_run", exist_ok=True)
    imgsz = config.get("imgsz", config.get("img"))
    if imgsz:
        val_kwargs["imgsz"] = imgsz
    if args.device is not None:
        val_kwargs["device"] = args.device

    try:
        model = YOLO(str(weights))
        results = model.val(**val_kwargs)
    finally:
        try:
            os.unlink(data_yaml)
        except OSError:
            pass

    rd = results.results_dict or {}
    metrics = {
        "precision": rd.get("metrics/precision(B)"),
        "recall": rd.get("metrics/recall(B)"),
        "mAP50": rd.get("metrics/mAP50(B)"),
        "mAP50-95": rd.get("metrics/mAP50-95(B)"),
    }
    # Mask metrics are present for -seg models.
    if "metrics/mAP50(M)" in rd:
        metrics.update({
            "precision_mask": rd.get("metrics/precision(M)"),
            "recall_mask": rd.get("metrics/recall(M)"),
            "mAP50_mask": rd.get("metrics/mAP50(M)"),
            "mAP50-95_mask": rd.get("metrics/mAP50-95(M)"),
        })
    metrics = {k: float(v) for k, v in metrics.items() if v is not None}

    timings = InferenceTimings()
    predict_kwargs = {key: val_kwargs[key] for key in ("imgsz", "device") if key in val_kwargs}
    for result in model.predict(images_dir, stream=True, verbose=False, **predict_kwargs):
        timings.add(result.speed["preprocess"], result.speed["inference"], result.speed["postprocess"])
    metrics.update(timings.metrics())

    num_images = len(list((split_dir / "images").iterdir()))
    save_report("object_detection", args.commessa, args.modello, weights,
                split_dir, num_images, metrics, artifacts_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
