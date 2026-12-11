import argparse
import os
import sys

import pytorch_lightning as pl
import yaml
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint


# Custom callback to capture best metrics
class MetricsCaptureCallback(Callback):
    def __init__(self, monitor='valid_loss', mode='min'):
        super().__init__()
        self.monitor = monitor
        self.mode = mode
        self.best_score = float('inf') if mode == 'min' else float('-inf')
        self.best_metrics = {}

    def on_validation_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        current_score = metrics.get(self.monitor)

        if current_score is None:
            return

        if (self.mode == 'min' and current_score < self.best_score) or \
           (self.mode == 'max' and current_score > self.best_score):
            self.best_score = current_score
            self.best_metrics['best_val_loss'] = metrics.get('valid_loss')
            #self.best_metrics['best_val_accuracy'] = metrics.get('valid_dataset_iou') # o 'valid_per_image_iou'

# Ensure scripts directory is in sys.path to allow central config import
scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import PATHS, project_artifacts_path, project_config_path
from data_splitter import perform_segmentation_auto_split
from onnx_utils import add_onnx_metadata
from src.data.datamodule import SegmentationDataModule
from src.models.unet import SegmentationModels
from src.utils.dataset_utils import show_augmentation_samples


def load_config(config_path):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return config

def main():
    parser = argparse.ArgumentParser(description="Train a segmentation model.")
    parser.add_argument('commessa', help='Project number (e.g., 1230)')
    parser.add_argument('modello', help='Station number (e.g., st1)')
    args = parser.parse_args()

    # --- Dynamic Path Construction ---
    config_path = str(project_config_path(args.commessa, args.modello))
    output_dir = os.path.join(project_artifacts_path(args.commessa, args.modello), "models")
    dataset_root = os.path.join(PATHS["data"], args.commessa, args.modello, "dataset")
    os.makedirs(output_dir, exist_ok=True)

    config = load_config(config_path)
    print(f"Configuration loaded from {config_path}")
    print(f"[SUMMARY] Input image size: {config['model']['input_size']}")
    print(f"[SUMMARY] Epochs: {config['training']['epochs']}")

    # --- Dataset Handling ---
    # The datamodule loads <splits_dir>/{train,val[,test]}/{images,masks}. With
    # auto_split the splits live in the split output folder (e.g. dataset/tmp_split);
    # without it the user provides dataset/{train,val} directly.
    if config.get('auto_split', {}).get('enabled', False):
        print("Auto-split enabled. Preparing to split dataset...")
        splits_dir = perform_segmentation_auto_split(config, dataset_root)
        if not splits_dir:
            print("[ERROR] Auto-split failed: check 'auto_split' in the config.")
            sys.exit(1)
        config['splits_dir'] = splits_dir
    else:
        print("Using the already-split directories in the dataset...")
        config['splits_dir'] = dataset_root

    # --- Model and DataModule Initialization ---
    model_cfg = config['model']
    model = SegmentationModels(
        model_cfg.get('architecture', 'fpn'),
        model_cfg.get('backbone', 'resnet34'),
        in_channels=model_cfg.get('in_channels', 3),
        out_classes=model_cfg.get('out_classes', 1),
        lr=config['training'].get('lr', 2e-4),
    )
    data_module = SegmentationDataModule(config)

    if config.get('show_augmentation_samples', True):
        preview_path = os.path.join(project_artifacts_path(args.commessa, args.modello), "logs", "augmentations_preview.png")
        show_augmentation_samples(data_module, preview_path)

    # --- Checkpoint Callback ---
    output_cfg = config.get('output', {})
    monitor_metric = output_cfg.get('monitor', 'valid_loss')
    monitor_mode = output_cfg.get('mode', 'min')

    checkpoint_callback = ModelCheckpoint(
        monitor=monitor_metric,
        dirpath=output_dir,
        filename=output_cfg.get('checkpoint_name', 'best_model_{epoch}-{valid_loss:.2f}'),
        save_top_k=output_cfg.get('save_top_k', 1),
        mode=monitor_mode,
        verbose=True,
    )
    metrics_capture_callback = MetricsCaptureCallback(monitor=monitor_metric, mode=monitor_mode)

    # --- Trainer ---
    trainer_cfg = config['training']
    callbacks = [checkpoint_callback, metrics_capture_callback]

    # Early stopping: `training.patience` epochs without improvement on the same
    # metric the checkpoint monitors. Absent/None/0 = run all the epochs.
    patience = trainer_cfg.get('patience')
    patience = int(patience) if patience else 0
    if patience:
        print(f"[SUMMARY] Early stopping: patience {patience} epochs on '{monitor_metric}'")
        callbacks.append(EarlyStopping(monitor=monitor_metric, mode=monitor_mode,
                                       patience=patience, verbose=True))

    trainer = pl.Trainer(
        max_epochs=trainer_cfg.get('epochs', 50),
        callbacks=callbacks,
        logger=False,
    )

    # --- Train ---
    trainer.fit(model, datamodule=data_module)

    # --- ONNX EXPORT (using dedicated script) ---
    try:
        import subprocess
        import tempfile

        print("\n--- Starting ONNX conversion ---")
        best_model_path = checkpoint_callback.best_model_path

        if best_model_path and os.path.exists(best_model_path):
            print(f"Best model found at: {best_model_path}")

            # 1. Crea una copia temporanea del file di configurazione. Il path del
            # checkpoint è assoluto: un relpath si romperebbe quando la data root
            # (VISION_DATA_ROOT) vive fuori dall'albero del repo.
            temp_config_path = None
            with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.yaml') as tmp_f:
                config['inference'] = {'model_path': os.path.abspath(best_model_path)}
                yaml.dump(config, tmp_f)
                temp_config_path = tmp_f.name

            print(f"Temporary configuration created at: {temp_config_path}")

            # 2. Definisci i percorsi per lo script di conversione
            convert_script_path = PATHS["segmentation_export"]
            final_output_dir = os.path.join(project_artifacts_path(args.commessa, args.modello), "onnx_models")
            os.makedirs(final_output_dir, exist_ok=True)

            # 3. Esegui lo script di conversione
            command = [
                sys.executable,
                convert_script_path,
                "--config", temp_config_path,
                "--output_dir", final_output_dir
            ]

            print(f"Running command: {' '.join(command)}")
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            print(f"ONNX conversion complete. Script output:\n{result.stdout}")

            # --- AGGIUNTA METADATI AL MODELLO ONNX ---
            # Il file appena esportato è il .onnx più recente nella cartella di
            # output (niente nomi ricostruiti a mano: il nome dipende da
            # architettura/backbone e vive nello script di export).
            import glob
            produced = sorted(
                glob.glob(os.path.join(final_output_dir, "*.onnx")),
                key=os.path.getmtime,
                reverse=True,
            )
            final_onnx_path = produced[0] if produced else None

            if not final_onnx_path:
                print(f"[WARN] No ONNX file found in {final_output_dir}. Skipping metadata.")
            else:
                print("Adding performance metadata to the ONNX model...")
                best_metrics = metrics_capture_callback.best_metrics
                best_loss = best_metrics.get('best_val_loss')
                #best_accuracy = best_metrics.get('best_val_accuracy')

                if best_loss is None:# or best_accuracy is None:
                    print("[WARN] Invalid metrics, metadata not added.")
                else:
                    metadata = {
                        "best_val_loss": f"{best_loss:.4f}",
                    }
                    if add_onnx_metadata(final_onnx_path, metadata, logger=print):
                        print(f"Metadata added: best_val_loss={best_loss:.4f}") #best_val_accuracy={best_accuracy:.4f}")

            # 4. Pulisci il file di configurazione temporaneo
            if temp_config_path and os.path.exists(temp_config_path):
                os.remove(temp_config_path)
                print("Temporary configuration file removed.")

        else:
            print("[WARN] No 'best' model found. Skipping ONNX conversion.")

    except FileNotFoundError as e:
        print(f"--- ERROR: file not found during ONNX conversion: {e} ---")
    except subprocess.CalledProcessError as e:
        print("--- ERROR while running the ONNX conversion script ---")
        print(f"Return code: {e.returncode}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
    except Exception as e:
        print(f"--- UNEXPECTED ERROR during ONNX conversion: {e} ---")

if __name__ == "__main__":
    main()
