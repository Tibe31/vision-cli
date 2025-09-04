"""Test This script performs inference on the test dataset and saves the output visualizations into a directory."""

# Copyright (C) 2022 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from argparse import ArgumentParser, Namespace
import os
import sys
import glob

# Ensure scripts directory is in sys.path to allow central config import
scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from pytorch_lightning import Trainer, seed_everything

from anomalib.config import get_configurable_parameters
from anomalib.data import get_datamodule
from anomalib.models import get_model
from anomalib.utils.callbacks import get_callbacks
from config_paths import PATHS

def get_parser() -> ArgumentParser:
    """Get parser.

    Returns:
        ArgumentParser: The parser object.
    """
    parser = ArgumentParser()
    parser.add_argument("--model", type=str, default="stfpm", help="Name of the algorithm to train/test")
    parser.add_argument("--config", type=str, required=False, help="Path to a model config file")
    parser.add_argument("--weight_file", type=str, default="weights/model.ckpt")

    return parser

def test(args: Namespace):
    """Test an anomaly model.

    Args:
        args (Namespace): The arguments from the command line.
    """
    # Resolve weight file: if a directory is provided, interactively choose a .ckpt inside
    try:
        if args.weight_file and os.path.isdir(args.weight_file):
            ckpt_files = sorted(glob.glob(os.path.join(args.weight_file, "*.ckpt")))
            if not ckpt_files:
                print(f"[ERRORE] Nessun file .ckpt trovato in {args.weight_file}")
                return
            elif len(ckpt_files) == 1:
                selected_ckpt = ckpt_files[0]
                print(f"[INFO] Trovato un singolo modello, usando: {os.path.basename(selected_ckpt)}")
            else:
                print("Trovati più modelli. Scegli quale usare:")
                for i, f in enumerate(ckpt_files):
                    print(f"  [{i+1}] {os.path.basename(f)}")
                while True:
                    try:
                        choice = int(input(f"Inserisci il numero del modello (1-{len(ckpt_files)}): "))
                        if 1 <= choice <= len(ckpt_files):
                            selected_ckpt = ckpt_files[choice - 1]
                            break
                        else:
                            print(f"Numero non valido. Inserisci un numero tra 1 e {len(ckpt_files)}.")
                    except ValueError:
                        print("Input non valido. Inserisci un numero.")
            args.weight_file = selected_ckpt
            print(f"[INFO] Caricamento modello da: {args.weight_file}")
    except Exception as e:
        print(f"[WARN] Impossibile risolvere il weight_file: {e}")

    config = get_configurable_parameters(
        model_name=args.model,
        config_path=args.config,
        weight_file=args.weight_file,
    )

    # Normalize paths to project_root/ai-data regardless of what's inside config.yaml
    try:
        from pathlib import Path
        from omegaconf import OmegaConf
        OmegaConf.set_struct(config, False)
        if args.config:
            cfg_path = Path(args.config)
            station_dir = cfg_path.parent
            commission_dir = station_dir.parent
            
            dataset_root = Path(PATHS["data"]) / commission_dir.name / station_dir.name / "dataset"
            artifacts_root = Path(PATHS["artifacts"]) / commission_dir.name / station_dir.name

            if hasattr(config, "dataset"):
                # Force absolute dataset path and subdirs to avoid root mis-combination
                config.dataset.path = str(dataset_root)
                normal_key = getattr(config.dataset, "normal_dir", None)
                abnormal_key = getattr(config.dataset, "abnormal_dir", None)
                normal_test_key = getattr(config.dataset, "normal_test_dir", None)
                if normal_key:
                    config.dataset.normal_dir = str(dataset_root / str(normal_key))
                if abnormal_key:
                    config.dataset.abnormal_dir = str(dataset_root / str(abnormal_key))
                if normal_test_key:
                    config.dataset.normal_test_dir = str(dataset_root / str(normal_test_key))

            if hasattr(config, "project"):
                config.project.path = str(artifacts_root)
    except Exception:
        pass

    if config.project.seed:
        seed_everything(config.project.seed)

    datamodule = get_datamodule(config)
    model = get_model(config)

    callbacks = get_callbacks(config)

    trainer = Trainer(callbacks=callbacks, **config.trainer)
    trainer.test(model=model, datamodule=datamodule)


if __name__ == "__main__":
    args = get_parser().parse_args()
    test(args)
