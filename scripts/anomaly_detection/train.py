"""Anomalib Training Script.

This script reads the name of the model or config file from command
line, train/test the anomaly model to get quantitative and qualitative
results.
"""

# Copyright (C) 2022 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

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

    if args.log_level == "ERROR":
        warnings.filterwarnings("ignore")

    # Path al file di configurazione
    cfg_path = os.path.join(PATHS["data"], args.commessa, args.modello, args.config)
    config = get_configurable_parameters(model_name=args.model, config_path=cfg_path)

    # Normalize paths to project_root/arche-data regardless of what's inside config.yaml
    try:
        from pathlib import Path
        from omegaconf import OmegaConf
        OmegaConf.set_struct(config, False)
        
        # Determina i percorsi di base solo se necessario
        dataset_root = Path(PATHS["data"]) / args.commessa / args.modello / "dataset"
        artifacts_root = Path(PATHS["artifacts"]) / args.commessa / args.modello

        if hasattr(config, "dataset"):
            # Se root/path non è impostato o non è assoluto, usa quello calcolato
            current_root = getattr(config.dataset, "root", getattr(config.dataset, "path", None))
            if not current_root or not Path(current_root).is_absolute():
                config.dataset.path = str(dataset_root)
            
            # Mappatura chiavi da config_paths.py (train_dir -> normal_dir, etc.)
            # Anomalib Folder dataset si aspetta: normal_dir, abnormal_dir, normal_test_dir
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
            # Se project.path non è impostato o non è assoluto, usa artifacts_root
            if not getattr(config.project, "path", None) or not Path(config.project.path).is_absolute():
                config.project.path = str(artifacts_root)
    except Exception as e:
        print(f"[WARN] Errore durante la normalizzazione dei path: {e}")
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
    print("Training the model.")
    trainer.fit(model=model, datamodule=datamodule)

    print("Loading the best model weights.")
    load_model_callback = LoadModelCallback(weights_path=trainer.checkpoint_callback.best_model_path)
    trainer.callbacks.insert(0, load_model_callback)  # pylint: disable=no-member

    if config.dataset.test_split_mode == TestSplitMode.NONE:
        print("No test set provided. Skipping test stage.")
    else:
        print("Testing the model.")
        trainer.test(model=model, datamodule=datamodule)

    # --- CUSTOM ONNX COPY ---
    try:
        import shutil
        from pathlib import Path

        print("Checking for ONNX model to copy...")
        
        # --- Percorso Sorgente (corrected) ---
        # The ONNX file is in a sibling folder to the 'checkpoints' directory that contains the best model.
        checkpoints_dir = Path(trainer.checkpoint_callback.best_model_path).parent
        version_dir = checkpoints_dir.parent
        source_onnx_path = version_dir / "weights" /  "onnx" / "model.onnx"

        # Fallback: if export_mode is onnx but file is missing, try exporting now.
        export_mode = None
        if "optimization" in config and config.optimization.get("export_mode") is not None:
            export_mode = str(config.optimization.export_mode).lower()
        if export_mode == "onnx" and not source_onnx_path.exists():
            print("[WARN] ONNX mancante dopo il training. Avvio export ONNX di fallback...")
            try:
                from anomalib.deploy.export import ExportMode, export  # pylint: disable=import-outside-toplevel

                input_size = None
                if "model" in config and config.model.get("input_size") is not None:
                    input_size = config.model.input_size
                if input_size is None:
                    image_size = config.dataset.image_size
                    input_size = (image_size, image_size) if isinstance(image_size, int) else tuple(image_size)

                export(
                    task=trainer.datamodule.test_data.task,
                    input_size=input_size,
                    transform=trainer.datamodule.test_data.transform.to_dict(),
                    model=model,
                    export_root=config.project.path,
                    export_mode=ExportMode.ONNX,
                )
            except Exception as e:
                print(f"[WARN] Export ONNX di fallback fallito: {e}")

        # --- Percorso Destinazione ---
        destination_dir = artifacts_root / "onnx_models"
        destination_onnx_path = destination_dir / f"{args.modello}.onnx"

        if source_onnx_path.exists():
            print(f"Found ONNX model at {source_onnx_path}")
            destination_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_onnx_path, destination_onnx_path)
            print(f"Successfully copied ONNX model to {destination_onnx_path}")

            # --- COPIA METADATA ---
            source_metadata_path = source_onnx_path.parent / "metadata.json"
            destination_metadata_path = destination_dir / f"{args.modello}.json"

            if source_metadata_path.exists():
                print(f"Found metadata.json at {source_metadata_path}")
                shutil.copy2(source_metadata_path, destination_metadata_path)
                print(f"Successfully copied metadata.json to {destination_metadata_path}")
            else:
                print(f"Could not find metadata.json at {source_metadata_path}. Skipping copy.")
        else:
            print(f"Could not find ONNX model at {source_onnx_path}. Skipping copy.")

    except Exception as e:
        print(f"--- ERRORE IMPREVISTO durante la copia del modello ONNX: {e} ---")


if __name__ == "__main__":
    args = get_parser().parse_args()
    train(args)
