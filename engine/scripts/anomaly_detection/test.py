"""Anomaly detection inference script.

Runs inference on a test image set and saves output visualisations.
Paths are normalised at runtime against the project's data layout
so the script works independently of what is written in ``config.yaml``.

Usage::

    uv run --project ../../envs/anomaly_detection python test.py <commessa> <modello> <images_path> <outputs_path> <model_dir> [--threshold 0.5]
"""

# Copyright (C) 2022 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import base64
import json
import logging
import os
import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path

# Ensure the shared scripts/ directory is importable.
scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from anomalib.config import get_configurable_parameters
from anomalib.data import get_datamodule
from anomalib.models import get_model
from anomalib.utils.callbacks import get_callbacks
from config_paths import PATHS, project_artifacts_path, project_config_path
from inference_timing import InferenceTimings, synchronized_time
from omegaconf import OmegaConf
from PIL import Image
from pytorch_lightning import Callback, Trainer, seed_everything
from shared_utils import select_model_interactively
from torch_compat import allow_full_checkpoint_load

# anomalib 0.7 restores checkpoints with a bare torch.load(), which PyTorch 2.6+
# rejects (weights_only defaults to True). See torch_compat for the details.
allow_full_checkpoint_load()

logger = logging.getLogger(__name__)


def get_parser() -> ArgumentParser:
    """Return the CLI argument parser."""
    parser = ArgumentParser(description="Anomaly detection testing script.")
    parser.add_argument("commessa", help="Project ID (e.g., 1870)")
    parser.add_argument("modello", help="Model name (e.g., st1)")
    parser.add_argument("images_path", type=str, help="Path to test image directory.")
    parser.add_argument("outputs_path", type=str, help="Path for output masks.")
    parser.add_argument(
        "model_dir", type=str, help="Directory containing the trained model checkpoint."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override anomaly threshold (0-1).",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Checkpoint to use; skips the interactive selection.",
    )
    return parser


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _has_images(directory) -> bool:
    """True if ``directory`` holds at least one image (recursively)."""
    path = Path(directory)
    if not path.is_dir():
        return False
    return any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in path.rglob("*"))


def _normalize_config_paths(
    config,
    dataset_root: Path,
    artifacts_root: Path,
    images_path: str,
    outputs_path: str,
) -> None:
    """Override relative/missing paths in the anomalib config.

    Args:
        config: Anomalib OmegaConf config object.
        dataset_root: Absolute path to the project dataset directory.
        artifacts_root: Absolute path to the project artifacts directory.
        images_path: CLI-provided test images path (may be empty string).
        outputs_path: CLI-provided output path (may be empty string).
    """
    OmegaConf.set_struct(config, False)

    if hasattr(config, "dataset"):
        current_root = getattr(config.dataset, "root", getattr(config.dataset, "path", None))
        if not current_root or not Path(current_root).is_absolute():
            # anomalib reads a different key per dataset format: `root` for
            # folder/folder_3d, `path` for mvtec/btech/... Set both, otherwise a
            # relative template path is resolved against the CWD and the run dies
            # with "Found 0 normal images in <wrong path>".
            config.dataset.path = str(dataset_root)
            config.dataset.root = str(dataset_root)

        normal_key = getattr(config.dataset, PATHS["training_conf_key"], None)
        abnormal_key = getattr(config.dataset, PATHS["abnormal_conf_key"], None)
        normal_test_key = getattr(config.dataset, PATHS["testing_conf_key"], None)

        if normal_key and not getattr(config.dataset, "normal_dir", None):
            config.dataset.normal_dir = str(normal_key)
        if abnormal_key and not getattr(config.dataset, "abnormal_dir", None):
            config.dataset.abnormal_dir = str(abnormal_key)

        # Use the CLI-provided folder only when it actually holds images. The
        # project scaffold creates an empty `test_folder` and anomaly detection
        # does not auto-populate it (needs_test_folder=False), so accepting it
        # just because it exists made anomalib fail with
        # "Found 0 normal_test images"; fall back to the config's test dir.
        if images_path and _has_images(images_path):
            config.dataset.normal_test_dir = str(Path(images_path).absolute())
        else:
            if images_path and os.path.isdir(images_path):
                print(f"[WARN] No image in '{images_path}': using the project's "
                      "test folder from config.yaml instead.")
            if normal_test_key and not getattr(config.dataset, "normal_test_dir", None):
                config.dataset.normal_test_dir = str(normal_test_key)

    if hasattr(config, "project"):
        if outputs_path:
            os.makedirs(outputs_path, exist_ok=True)
            config.project.path = str(Path(outputs_path).absolute())
        elif not getattr(config.project, "path", None) or not Path(config.project.path).is_absolute():
            config.project.path = str(artifacts_root)


class TimedDataset:
    def __init__(self, dataset):
        self.dataset = dataset

    @property
    def is_setup(self):
        return self.dataset.is_setup

    @property
    def task(self):
        return self.dataset.task

    @property
    def transform(self):
        return self.dataset.transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        start = synchronized_time()
        item = self.dataset[index]
        item["vision_preprocess_ms"] = (synchronized_time() - start) * 1000
        return item


class AnomalyTiming(Callback):
    def __init__(self):
        self.timings = InferenceTimings()
        self.boundaries = []
        self.hooks = []

    def on_test_start(self, trainer, pl_module):
        self.hooks = [
            pl_module.model.register_forward_pre_hook(
                lambda *args: self.boundaries.append(synchronized_time(pl_module.device))),
            pl_module.model.register_forward_hook(
                lambda *args: self.boundaries.append(synchronized_time(pl_module.device))),
        ]

    def on_test_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        self.boundaries.clear()
        self.preprocessing = batch.pop("vision_preprocess_ms")
        self.batch_start = synchronized_time(pl_module.device)

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        end = synchronized_time(pl_module.device)
        if len(self.boundaries) == 2:
            forward, decode = self.boundaries
            self.timings.add(float(self.preprocessing.sum()) + (forward - self.batch_start) * 1000,
                             (decode - forward) * 1000, (end - decode) * 1000,
                             images=len(self.preprocessing))

    def on_test_end(self, trainer, pl_module):
        for hook in self.hooks:
            hook.remove()


def test_onnx(args, model_path, dataset_root):
    from anomaly_detection.predictor import build_predictor

    source = Path(args.images_path)
    if not _has_images(source):
        source = dataset_root / "test"
    if not _has_images(source):
        raise SystemExit(f"No test images found in {source}.")
    output = Path(args.outputs_path)
    output.mkdir(parents=True, exist_ok=True)
    started = synchronized_time()
    predict, meta = build_predictor(args.commessa, args.modello, model_path, "cpu")
    load_ms = (synchronized_time() - started) * 1000
    timings = InferenceTimings()
    predictions = []
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        with Image.open(path) as loaded:
            image = loaded.convert("RGB")
        start = synchronized_time()
        boundaries = []
        result = predict(image, args.threshold, boundaries)
        timings.add_boundaries(start, *boundaries, synchronized_time())
        heatmap = result.pop("heatmap_png_base64", None)
        target = output / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if heatmap:
            target.with_suffix(".png").write_bytes(base64.b64decode(heatmap))
        else:
            image.save(target.with_suffix(".png"))
        predictions.append({"image": str(path.relative_to(source)), **result})
    (output / "predictions.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    timings.save(output, model_path, meta["engine"], meta["device"], load_ms)


def test(args: Namespace) -> None:
    """Run anomaly detection inference.

    Args:
        args: Parsed CLI arguments.
    """
    if args.model_path:  # non-interactive: explicit checkpoint from the CLI
        if not os.path.exists(args.model_path):
            print(f"[ERROR] Checkpoint not found: {args.model_path}")
            return
        model_path = args.model_path
    else:
        model_path = select_model_interactively(args.model_dir)
    if not model_path:
        return
    print(f"[INFO] Loading model from: {model_path}")

    dataset_root = Path(PATHS["data"]) / args.commessa / args.modello / "dataset"
    if str(model_path).lower().endswith(".onnx"):
        test_onnx(args, model_path, dataset_root)
        return
    cfg_path = project_config_path(args.commessa, args.modello)
    config = get_configurable_parameters(
        model_name=args.modello,
        config_path=cfg_path,
        weight_file=model_path,
    )

    config.visualization.show_images = False
    artifacts_root = project_artifacts_path(args.commessa, args.modello)

    try:
        _normalize_config_paths(
            config, dataset_root, artifacts_root, args.images_path, args.outputs_path
        )
    except (AttributeError, KeyError) as exc:
        logger.warning("Config path normalization skipped: %s", exc)

    if args.threshold is not None:
        try:
            config.metrics.threshold.method = "manual"
            config.metrics.threshold.manual_image = float(args.threshold)
            config.metrics.threshold.manual_pixel = float(args.threshold)
        except (AttributeError, KeyError) as exc:
            logger.warning("Could not override threshold: %s", exc)

    if config.project.get("seed") is not None:
        seed_everything(config.project.seed)

    datamodule = get_datamodule(config)
    model = get_model(config)
    datamodule.prepare_data()
    datamodule.setup("test")
    datamodule.test_data = TimedDataset(datamodule.test_data)
    timing = AnomalyTiming()
    callbacks = [timing, *get_callbacks(config)]
    trainer = Trainer(callbacks=callbacks, **config.trainer)
    trainer.test(model=model, datamodule=datamodule)
    timing.timings.save(args.outputs_path, model_path, "PyTorch", model.device)

    print(f"[INFO] Test complete. Results saved to: {args.outputs_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    test(get_parser().parse_args())
