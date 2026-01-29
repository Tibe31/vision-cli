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

    # Normalize paths to project_root/ai-data regardless of what's inside config.yaml
    try:
        from pathlib import Path
        from omegaconf import OmegaConf
        OmegaConf.set_struct(config, False)
        station_dir = cfg_path.parent
        commission_dir = station_dir.parent
        
        dataset_root = Path(PATHS["data"]) / commission_dir.name / station_dir.name / "dataset"
        artifacts_root = Path(PATHS["artifacts"]) / commission_dir.name / station_dir.name

        if hasattr(config, "dataset"):
            # Force absolute dataset path and subdirs to avoid root mis-combination
            config.dataset.path = str(dataset_root)
            normal_key = getattr(config.dataset, PATHS["training_conf_key"], None)
            abnormal_key = getattr(config.dataset, PATHS["abnormal_conf_key"], None)
            normal_test_key = getattr(config.dataset, PATHS["testing_conf_key"], None)
            if normal_key:
                config.dataset.normal_dir = str(dataset_root / str(normal_key))
            if abnormal_key:
                config.dataset.abnormal_dir = str(dataset_root / str(abnormal_key))
            if normal_test_key:
                config.dataset.normal_test_dir = Path(args.images_path)

        if hasattr(config, "project"):
            # Use the user-provided path for outputs, creating it if it doesn't exist
            os.makedirs(args.outputs_path, exist_ok=True)
            config.project.path = args.outputs_path
    except Exception:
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
