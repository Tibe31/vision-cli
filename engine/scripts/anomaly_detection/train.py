"""Anomalib Training Script.

This script reads the name of the model or config file from command
line, train/test the anomaly model to get quantitative and qualitative
results.
"""

# Copyright (C) 2022 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import logging
import os
import sys
import warnings
from argparse import ArgumentParser, Namespace
from pathlib import Path

# Ensure scripts directory is in sys.path to allow central config import
scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from anomalib.config import get_configurable_parameters
from anomalib.data import get_datamodule
from anomalib.data.utils import TestSplitMode
from anomalib.models import get_model
from anomalib.utils.callbacks import LoadModelCallback, get_callbacks
from anomalib.utils.loggers import get_experiment_logger
from config_paths import PATHS, project_artifacts_path, project_config_path
from omegaconf import OmegaConf
from pytorch_lightning import Trainer, seed_everything
from torch_compat import allow_full_checkpoint_load

# The post-fit test stage reloads the best checkpoint with a bare torch.load(),
# which PyTorch 2.6+ rejects (weights_only defaults to True). See torch_compat.
allow_full_checkpoint_load()

logger = logging.getLogger(__name__)


def get_parser() -> ArgumentParser:
    """Get parser.

    Returns:
        ArgumentParser: The parser object.
    """
    parser = ArgumentParser()
    parser.add_argument("commessa", help="Project number (e.g., 1230)")
    parser.add_argument("modello", help="Station number (e.g., st1)")
    parser.add_argument("--model", type=str, default="padim", help="Name of the algorithm to train/test")
    parser.add_argument("--config", type=str, required=False, help="Path to a model config file", default='config.yaml')
    parser.add_argument("--log-level", type=str, default="INFO", help="<DEBUG, INFO, WARNING, ERROR>")

    return parser


def _normalize_config_paths(config, dataset_root: Path, artifacts_root: Path) -> None:
    """Normalize dataset and artifact paths inside the anomalib OmegaConf config.

    Overrides relative or missing paths so the training run is always rooted
    at the project's data layout, regardless of what config.yaml contains.

    Args:
        config: Anomalib OmegaConf config object (already unlocked via set_struct).
        dataset_root: Absolute path to the dataset directory for this model.
        artifacts_root: Absolute path to the artifacts directory for this model.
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
        if normal_test_key and not getattr(config.dataset, "normal_test_dir", None):
            config.dataset.normal_test_dir = str(normal_test_key)

    if hasattr(config, "project"):
        if not getattr(config.project, "path", None) or not Path(config.project.path).is_absolute():
            config.project.path = str(artifacts_root)


def _copy_onnx_artifacts(trainer, model, config, args: Namespace, artifacts_root: Path) -> None:
    """Copy the ONNX model and metadata produced by anomalib to the project artifacts dir.

    If anomalib was configured to export ONNX (``optimization.export_mode: onnx``)
    but the file is missing after training, an ONNX export is attempted as a
    fallback before copying.

    Args:
        trainer: The fitted PyTorch Lightning Trainer instance.
        model: The trained anomalib model (used by the ONNX export fallback).
        config: The anomalib OmegaConf config (used by the ONNX export fallback).
        args: Parsed CLI arguments (needs ``args.modello``).
        artifacts_root: Absolute path to the artifacts directory for this model.
    """
    import shutil

    print("Checking for ONNX model to copy...")
    checkpoints_dir = Path(trainer.checkpoint_callback.best_model_path).parent
    version_dir = checkpoints_dir.parent
    source_onnx_path = version_dir / "weights" / "onnx" / "model.onnx"

    # Fallback: if export_mode is onnx but the file is missing, export it now.
    export_mode = None
    if "optimization" in config and config.optimization.get("export_mode") is not None:
        export_mode = str(config.optimization.export_mode).lower()
    if export_mode == "onnx" and not source_onnx_path.exists():
        print("[WARN] ONNX missing after training. Running fallback ONNX export...")
        try:
            from anomalib.deploy.export import ExportMode, export

            input_size = None
            if "model" in config and config.model.get("input_size") is not None:
                input_size = config.model.input_size
            if input_size is None:
                image_size = config.dataset.image_size
                input_size = (
                    (image_size, image_size)
                    if isinstance(image_size, int)
                    else tuple(image_size)
                )
            export(
                task=trainer.datamodule.test_data.task,
                input_size=input_size,
                transform=trainer.datamodule.test_data.transform.to_dict(),
                model=model,
                export_root=config.project.path,
                export_mode=ExportMode.ONNX,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Fallback ONNX export failed: {exc}")

    destination_dir = artifacts_root / "onnx_models"
    destination_onnx_path = destination_dir / f"{args.modello}.onnx"

    if source_onnx_path.exists():
        print(f"Found ONNX model at {source_onnx_path}")
        destination_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_onnx_path, destination_onnx_path)
        print(f"Successfully copied ONNX model to {destination_onnx_path}")

        source_metadata_path = source_onnx_path.parent / "metadata.json"
        destination_metadata_path = destination_dir / f"{args.modello}.json"
        if source_metadata_path.exists():
            shutil.copy2(source_metadata_path, destination_metadata_path)
            print(f"Successfully copied metadata.json to {destination_metadata_path}")
        else:
            print(f"metadata.json not found at {source_metadata_path}. Skipping.")
    else:
        print(f"ONNX model not found at {source_onnx_path}. Skipping copy.")


def train(args: Namespace) -> None:
    """Train an anomaly detection model.

    Args:
        args: Parsed CLI arguments (commessa, modello, model, config, log_level).
    """
    if args.log_level == "ERROR":
        warnings.filterwarnings("ignore")

    cfg_path = (str(project_config_path(args.commessa, args.modello)) if args.config == "config.yaml"
                   else os.path.join(PATHS["data"], args.commessa, args.modello, args.config))
    config = get_configurable_parameters(model_name=args.model, config_path=cfg_path)

    # These must be defined before the normalization try-block so they remain
    # available later even if normalization raises an exception.
    dataset_root = Path(PATHS["data"]) / args.commessa / args.modello / "dataset"
    artifacts_root = project_artifacts_path(args.commessa, args.modello)

    try:
        _normalize_config_paths(config, dataset_root, artifacts_root)
    except (AttributeError, KeyError) as exc:
        logger.warning("Config path normalization skipped: %s", exc)

    print(f"[SUMMARY] Input image size: {config.dataset.image_size}")
    if config.project.get("seed") is not None:
        seed_everything(config.project.seed)

    datamodule = get_datamodule(config)
    model = get_model(config)
    experiment_logger = get_experiment_logger(config)
    callbacks = get_callbacks(config)

    from pytorch_lightning.callbacks import ModelCheckpoint
    models_path = os.path.join(project_artifacts_path(args.commessa, args.modello), "models")
    os.makedirs(models_path, exist_ok=True)
    print(f"[PATH OVERRIDE] Checkpoints path explicitly set to: {models_path}")

    for callback in callbacks:
        if isinstance(callback, ModelCheckpoint):
            callback.dirpath = models_path
            print("[CALLBACK OVERRIDE] Found and updated ModelCheckpoint.dirpath.")
            break

    trainer = Trainer(**config.trainer, logger=experiment_logger, callbacks=callbacks)
    print("Training the model.")
    trainer.fit(model=model, datamodule=datamodule)

    print("Loading the best model weights.")
    load_model_callback = LoadModelCallback(weights_path=trainer.checkpoint_callback.best_model_path)
    trainer.callbacks.insert(0, load_model_callback)  # pylint: disable=no-member

    if config.dataset.test_split_mode == TestSplitMode.NONE:
        print("No test set provided. Skipping test stage.")
    else:
        print("Testing the model.")
        # The test stage only *reports* metrics: the model is already trained and
        # checkpointed at this point. Don't let a failure here abort the run and
        # lose the ONNX export below (it silently cost a deliverable before).
        try:
            trainer.test(model=model, datamodule=datamodule)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Test stage failed ({type(exc).__name__}: {exc}); "
                  "the trained checkpoint is unaffected. Continuing with the ONNX export.")

    try:
        _copy_onnx_artifacts(trainer, model, config, args, artifacts_root)
    except Exception as exc:  # noqa: BLE001
        print(f"--- UNEXPECTED ERROR while copying the ONNX model: {exc} ---")


if __name__ == "__main__":
    args = get_parser().parse_args()
    train(args)
