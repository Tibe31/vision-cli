"""Test This script performs inference on the test dataset and saves the output visualizations into a directory."""

# Copyright (C) 2022 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from argparse import ArgumentParser, Namespace
import os
import sys
import glob

# Add parent directory to sys.path to allow imports from shared_utils
scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from pytorch_lightning import Trainer, seed_everything

from anomalib.config import get_configurable_parameters
from anomalib.data import get_datamodule
from anomalib.models import get_model
from anomalib.utils.callbacks import get_callbacks
from config_paths import PATHS
from shared_utils import select_model_interactively

def get_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Anomaly detection testing script (uniform CLI).")
    parser.add_argument("commessa", help="Project ID (e.g., 1870)")
    parser.add_argument("modello", help="Model name (e.g., st1)")
    parser.add_argument("images_path", type=str, help="Path to the directory of test images.")
    parser.add_argument("outputs_path", type=str, help="Path to the directory for output masks.")
    parser.add_argument("model_dir", type=str, help="Path to the directory containing the trained model checkpoint.")
    parser.add_argument("--threshold", type=float, default=None, help="Override anomaly threshold (0-1).")
    return parser


def test(args: Namespace):
    """Test an anomaly model.
    Args:
        args (Namespace): The arguments from the command line.
    """
    from pathlib import Path
    # Selezione interattiva del checkpoint
    model_path = select_model_interactively(args.model_dir)
    if not model_path:
        return
    print(f"[INFO] Caricamento modello da: {model_path}")

    cfg_path = Path(PATHS["data"]) / args.commessa / args.modello / "config.yaml"
    config = get_configurable_parameters(
        model_name=args.modello,
        config_path=cfg_path,
        weight_file=model_path
    )

    # Normalize paths to project_root/arche-data regardless of what's inside config.yaml
    try:
        from pathlib import Path
        from omegaconf import OmegaConf
        OmegaConf.set_struct(config, False)
        
        dataset_root = Path(PATHS["data"]) / args.commessa / args.modello / "dataset"
        artifacts_root = Path(PATHS["artifacts"]) / args.commessa / args.modello

        if hasattr(config, "dataset"):
            # Se root/path non è impostato o non è assoluto, usa quello calcolato
            current_root = getattr(config.dataset, "root", getattr(config.dataset, "path", None))
            if not current_root or not Path(current_root).is_absolute():
                config.dataset.path = str(dataset_root)
            
            # Mappatura chiavi da config_paths.py
            normal_key = getattr(config.dataset, PATHS["training_conf_key"], None)
            abnormal_key = getattr(config.dataset, PATHS["abnormal_conf_key"], None)
            normal_test_key = getattr(config.dataset, PATHS["testing_conf_key"], None)

            if normal_key and not getattr(config.dataset, "normal_dir", None):
                config.dataset.normal_dir = str(normal_key)
            if abnormal_key and not getattr(config.dataset, "abnormal_dir", None):
                config.dataset.abnormal_dir = str(abnormal_key)
            
            # Per il testing, se viene passata una cartella immagini valida via CLI, usala.
            # Altrimenti usa quella nel config.yaml.
            if args.images_path and os.path.isdir(args.images_path):
                config.dataset.normal_test_dir = str(Path(args.images_path).absolute())
            elif normal_test_key and not getattr(config.dataset, "normal_test_dir", None):
                config.dataset.normal_test_dir = str(normal_test_key)

        if hasattr(config, "project"):
            # Use the user-provided path for outputs if it exists, else artifacts_root
            if args.outputs_path:
                os.makedirs(args.outputs_path, exist_ok=True)
                config.project.path = str(Path(args.outputs_path).absolute())
            elif not getattr(config.project, "path", None) or not Path(config.project.path).is_absolute():
                config.project.path = str(artifacts_root)
    except Exception as e:
        print(f"[WARN] Errore durante la normalizzazione dei path: {e}")
        pass

    if args.threshold is not None:
        try:
            config.metrics.threshold.method = "manual"
            config.metrics.threshold.manual_image = float(args.threshold)
            config.metrics.threshold.manual_pixel = float(args.threshold)
        except Exception:
            pass

    if config.project.seed:
        seed_everything(config.project.seed)

    datamodule = get_datamodule(config)
    model = get_model(config)
    callbacks = get_callbacks(config)
    trainer = Trainer(callbacks=callbacks, **config.trainer)
    trainer.test(model=model, datamodule=datamodule)

    print(f"[INFO] Test completato. Risultati salvati in: {args.outputs_path}")

if __name__ == "__main__":
    args = get_parser().parse_args()
    test(args)
