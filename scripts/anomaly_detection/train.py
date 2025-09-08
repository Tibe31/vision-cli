"""Anomalib Training Script.

This script reads the name of the model or config file from command
line, train/test the anomaly model to get quantitative and qualitative
results.
"""

# Copyright (C) 2022 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import logging
import warnings
import os
import sys
from argparse import ArgumentParser, Namespace

# Ensure scripts directory is in sys.path to allow central config import
scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from pytorch_lightning import Trainer, seed_everything

from anomalib.config import get_configurable_parameters
from anomalib.data import get_datamodule
from anomalib.data.utils import TestSplitMode
from anomalib.models import get_model
from anomalib.utils.callbacks import LoadModelCallback, get_callbacks
from anomalib.utils.loggers import configure_logger, get_experiment_logger
from config_paths import PATHS

logger = logging.getLogger("anomalib")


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


def train(args: Namespace):
    """Train an anomaly model.

    Args:
        args (Namespace): The arguments from the command line.
    """

    configure_logger(level=args.log_level)

    if args.log_level == "ERROR":
        warnings.filterwarnings("ignore")

    # Path al file di configurazione
    cfg_path = os.path.join(PATHS["data"], args.commessa, args.modello, args.config)
    config = get_configurable_parameters(model_name=args.model, config_path=cfg_path)
    # Normalize paths to project_root/ai-data regardless of what's inside config.yaml
    try:
        from pathlib import Path
        cfg_path_obj = Path(cfg_path)
        station_dir = cfg_path_obj.parent
        commission_dir = station_dir.parent
            
        dataset_root = Path(PATHS["data"]) / args.commessa / args.modello / "dataset"
        artifacts_root = Path(PATHS["artifacts"]) / args.commessa / args.modello

        # Override using OmegaConf to ensure mutability
        try:
            from omegaconf import OmegaConf
            OmegaConf.set_struct(config, False)
        except Exception:
            pass

        if hasattr(config, "dataset"):
            config.dataset.path = str(dataset_root)
            # Force absolute subfolders so root is ignored downstream
            try:
                normal_key = getattr(config.dataset, "normal_dir", None)
                abnormal_key = getattr(config.dataset, "abnormal_dir", None)
                normal_test_key = getattr(config.dataset, "normal_test_dir", None)
                if normal_key:
                    config.dataset.normal_dir = str(dataset_root / str(normal_key))
                if abnormal_key:
                    config.dataset.abnormal_dir = str(dataset_root / str(abnormal_key))
                if normal_test_key:
                    config.dataset.normal_test_dir = str(dataset_root / str(normal_test_key))
            except Exception:
                pass
        if hasattr(config, "project"):
            config.project.path = str(artifacts_root)
        print(f"[PATH OVERRIDE] dataset.path = {config.dataset.path}")
        if hasattr(config.dataset, "normal_dir"):
            print(f"[PATH OVERRIDE] dataset.normal_dir = {config.dataset.normal_dir}")
        if hasattr(config.dataset, "abnormal_dir"):
            print(f"[PATH OVERRIDE] dataset.abnormal_dir = {config.dataset.abnormal_dir}")
        if hasattr(config.dataset, "normal_test_dir"):
            print(f"[PATH OVERRIDE] dataset.normal_test_dir = {config.dataset.normal_test_dir}")
        print(f"[PATH OVERRIDE] project.path = {config.project.path}")
    except Exception:
        pass
    print(f"[RIEPILOGO] Dimensione Immagine in Input: {config.dataset.image_size}")
    if config.project.get("seed") is not None:
        seed_everything(config.project.seed)

    datamodule = get_datamodule(config)
    model = get_model(config)
    experiment_logger = get_experiment_logger(config)
    callbacks = get_callbacks(config)

    # --- Manually override the checkpoint directory ---
    from pytorch_lightning.callbacks import ModelCheckpoint
    models_path = os.path.join(PATHS["artifacts"], args.commessa, args.modello, "models")
    os.makedirs(models_path, exist_ok=True)
    print(f"[PATH OVERRIDE] Checkpoints path explicitly set to: {models_path}")

    # Find the ModelCheckpoint callback from anomalib's list and update its dirpath
    for callback in callbacks:
        if isinstance(callback, ModelCheckpoint):
            callback.dirpath = models_path
            print(f"[CALLBACK OVERRIDE] Found and updated ModelCheckpoint.dirpath.")
            break
    # --- End of override ---

    trainer = Trainer(**config.trainer, logger=experiment_logger, callbacks=callbacks)
    logger.info("Training the model.")
    trainer.fit(model=model, datamodule=datamodule)

    logger.info("Loading the best model weights.")
    load_model_callback = LoadModelCallback(weights_path=trainer.checkpoint_callback.best_model_path)
    trainer.callbacks.insert(0, load_model_callback)  # pylint: disable=no-member

    if config.dataset.test_split_mode == TestSplitMode.NONE:
        logger.info("No test set provided. Skipping test stage.")
    else:
        logger.info("Testing the model.")
        trainer.test(model=model, datamodule=datamodule)

    # --- CUSTOM ONNX COPY ---
    try:
        import shutil
        from pathlib import Path

        logger.info("Checking for ONNX model to copy...")
        
        # --- Percorso Sorgente (corrected) ---
        # The ONNX file is in a sibling folder to the 'checkpoints' directory that contains the best model.
        checkpoints_dir = Path(trainer.checkpoint_callback.best_model_path).parent
        version_dir = checkpoints_dir.parent
        source_onnx_path = version_dir / "weights" / "onnx" / "model.onnx"

        # --- Percorso Destinazione ---
        destination_dir = artifacts_root / "onnx_models"
        destination_onnx_path = destination_dir / f"{args.modello}.onnx"

        if source_onnx_path.exists():
            logger.info(f"Found ONNX model at {source_onnx_path}")
            destination_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_onnx_path, destination_onnx_path)
            logger.info(f"Successfully copied ONNX model to {destination_onnx_path}")
        else:
            logger.warning(f"Could not find ONNX model at {source_onnx_path}. Skipping copy.")

    except Exception as e:
        logger.error(f"--- ERRORE IMPREVISTO durante la copia del modello ONNX: {e} ---")


if __name__ == "__main__":
    args = get_parser().parse_args()
    train(args)
