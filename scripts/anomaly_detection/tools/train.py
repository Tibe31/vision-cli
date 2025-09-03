"""Anomalib Training Script.

This script reads the name of the model or config file from command
line, train/test the anomaly model to get quantitative and qualitative
results.
"""

# Copyright (C) 2022 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import logging
import warnings
from argparse import ArgumentParser, Namespace

from pytorch_lightning import Trainer, seed_everything

from anomalib.config import get_configurable_parameters
from anomalib.data import get_datamodule
from anomalib.data.utils import TestSplitMode
from anomalib.models import get_model
from anomalib.utils.callbacks import LoadModelCallback, get_callbacks
from anomalib.utils.loggers import configure_logger, get_experiment_logger

logger = logging.getLogger("anomalib")


def get_parser() -> ArgumentParser:
    """Get parser.

    Returns:
        ArgumentParser: The parser object.
    """
    parser = ArgumentParser()
    parser.add_argument("--model", type=str, default="padim", help="Name of the algorithm to train/test")
    parser.add_argument("--config", type=str, required=False, help="Path to a model config file")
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

    config = get_configurable_parameters(model_name=args.model, config_path=args.config)
    # Normalize paths to project_root/ai-data regardless of what's inside config.yaml
    try:
        from pathlib import Path
        if args.config:
            cfg_path = Path(args.config)
            station_dir = cfg_path.parent
            commission_dir = station_dir.parent
            project_root = Path(__file__).resolve().parents[4]  # C:\AI_projects
            dataset_root = project_root / "ai-data" / "data" / commission_dir.name / station_dir.name / "dataset"
            artifacts_root = project_root / "ai-data" / "artifacts" / commission_dir.name / station_dir.name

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
        import os
        import shutil
        from pathlib import Path

        logger.info("Checking for ONNX model to copy...")
        
        # --- Percorso Sorgente ---
        # Percorso del checkpoint migliore
        best_ckpt_path = Path(trainer.checkpoint_callback.best_model_path)
        # Il file ONNX si trova in una cartella 'onnx' parallela a quella del checkpoint ('lightning')
        weights_dir = best_ckpt_path.parent.parent # Risale da /lightning/ a /weights/
        source_onnx_path = weights_dir / "onnx" / "model.onnx"

        # --- Percorso Destinazione ---
        # Ricostruisci il percorso radice dell'artefatto dal path del file di config per evitare ambiguità
        config_file_path = Path(args.config)
        station_dir = config_file_path.parent
        commission_dir = station_dir.parent
        from pathlib import Path
        project_root = Path(__file__).resolve().parents[4] # C:\AI_projects
        
        top_level_artifact_dir = project_root / "ai-data" / "artifacts" / commission_dir.name / station_dir.name
        destination_dir = top_level_artifact_dir / "onnx_models"
        destination_onnx_path = destination_dir / f"{station_dir.name}.onnx"

        if source_onnx_path.exists():
            logger.info(f"Found ONNX model at {source_onnx_path}")
            
            # Crea la cartella di destinazione se non esiste
            destination_dir.mkdir(parents=True, exist_ok=True)
            
            # Copia il file
            shutil.copy2(source_onnx_path, destination_onnx_path)
            
            logger.info(f"Successfully copied ONNX model to {destination_onnx_path}")
        else:
            logger.warning(f"Could not find ONNX model at {source_onnx_path}. Skipping copy.")

    except Exception as e:
        logger.error(f"--- ERRORE IMPREVISTO durante la copia del modello ONNX: {e} ---")


if __name__ == "__main__":
    args = get_parser().parse_args()
    train(args)
