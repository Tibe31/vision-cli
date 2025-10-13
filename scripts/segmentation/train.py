import os
import sys
import yaml
import argparse
import onnx
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, Callback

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

from config_paths import PATHS
from src.models.unet import SegmentationModels
from src.data.datamodule import SegmentationDataModule
from src.utils.dataset_utils import split_dataset, show_augmentation_samples

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main():
    parser = argparse.ArgumentParser(description="Train a segmentation model.")
    parser.add_argument('commessa', help='Project number (e.g., 1230)')
    parser.add_argument('modello', help='Station number (e.g., st1)')
    args = parser.parse_args()

    # --- Dynamic Path Construction ---
    config_path = os.path.join(PATHS["data"], args.commessa, args.modello, "config.yaml")
    output_dir = os.path.join(PATHS["artifacts"], args.commessa, args.modello, "models")
    dataset_root = os.path.join(PATHS["data"], args.commessa, args.modello, "dataset")
    os.makedirs(output_dir, exist_ok=True)

    config = load_config(config_path)
    print(f"Configuration loaded from {config_path}")
    print(f"[RIEPILOGO] Dimensione Immagine in Input: {config['model']['input_size']}")
    print(f"[RIEPILOGO] Numero Epoche: {config['training']['epochs']}")

    # --- Dataset Handling ---
    if config.get('auto_split', {}).get('enabled', False):
        print("Auto-split enabled. Preparing to split dataset...")
        split_dataset(config, dataset_root)
    else:
        print("Uso directory già divise nel dataset...")
        train_dir = os.path.join(dataset_root, config[PATHS["training_conf_key"]])  # Es: "train"
        val_dir = os.path.join(dataset_root, config[PATHS["validation_conf_key"]])  # Es: "val"
        test_dir = None
    
    config['splits_dir'] = dataset_root

    # --- Model and DataModule Initialization ---
    model_cfg = config['model']
    model = SegmentationModels(
        model_cfg.get('architecture', 'fpn'),
        model_cfg.get('backbone', 'resnet34'),
        in_channels=model_cfg.get('in_channels', 3),
        out_classes=model_cfg.get('out_classes', 1)
    )
    data_module = SegmentationDataModule(config)

    if config.get('show_augmentation_samples', True):
        print("Showing augmentation samples...")
        show_augmentation_samples(data_module)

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
    trainer = pl.Trainer(
        max_epochs=trainer_cfg.get('epochs', 50),
        callbacks=[checkpoint_callback, metrics_capture_callback],
        logger=False,
    )

    # --- Train ---
    trainer.fit(model, datamodule=data_module)

    # --- ONNX EXPORT (using dedicated script) ---
    try:
        import subprocess
        import tempfile

        print("\n--- Inizio Conversione in ONNX ---")
        best_model_path = checkpoint_callback.best_model_path

        if best_model_path and os.path.exists(best_model_path):
            print(f"Modello migliore trovato in: {best_model_path}")

            # 1. Crea una copia temporanea del file di configurazione
            temp_config_path = None
            with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.yaml') as tmp_f:
                config['inference'] = {
                    'model_path': os.path.relpath(best_model_path, PATHS["ai_projects_root"])
                }
                yaml.dump(config, tmp_f)
                temp_config_path = tmp_f.name
            
            print(f"Configurazione temporanea creata in: {temp_config_path}")

            # 2. Definisci i percorsi per lo script di conversione
            convert_script_path = PATHS["segmentation_export"]
            final_output_dir = os.path.join(PATHS["artifacts"], args.commessa, args.modello, "onnx_models")
            os.makedirs(final_output_dir, exist_ok=True)

            # 3. Esegui lo script di conversione
            command = [
                sys.executable,
                convert_script_path,
                "--config", temp_config_path,
                "--output_dir", final_output_dir
            ]

            print(f"Eseguo comando: {' '.join(command)}")
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            print(f"Conversione ONNX completata. Output dello script:\n{result.stdout}")

            # --- AGGIUNTA METADATI AL MODELLO ONNX ---
            # Costruisci il percorso del file ONNX basandoti sulla logica dello script di export
            h, w = config['model']['input_size']
            onnx_filename = f"unet_resnet34_{h}x{w}_fixed.onnx"
            final_onnx_path = os.path.join(final_output_dir, onnx_filename)

            if not os.path.exists(final_onnx_path):
                print(f"ATTENZIONE: File ONNX non trovato in {final_onnx_path}. Salto aggiunta metadati.")
            else:
                print("Aggiungo metadati di performance al modello ONNX...")
                best_metrics = metrics_capture_callback.best_metrics
                best_loss = best_metrics.get('best_val_loss')
                #best_accuracy = best_metrics.get('best_val_accuracy')

                if best_loss is None:# or best_accuracy is None:
                    print("ATTENZIONE: Metriche non valide, metadati non aggiunti.")
                else:
                    onnx_model = onnx.load(final_onnx_path)
                    onnx_model.metadata_props.append(onnx.StringStringEntryProto(key='best_val_loss', value=f'{best_loss:.4f}'))
                    #onnx_model.metadata_props.append(onnx.StringStringEntryProto(key='best_val_accuracy', value=f'{best_accuracy:.4f}')) # dataset_iou
                    onnx.save(onnx_model, final_onnx_path)
                    print(f"Metadati aggiunti: best_val_loss={best_loss:.4f}") #best_val_accuracy={best_accuracy:.4f}")

            # 4. Pulisci il file di configurazione temporaneo
            if temp_config_path and os.path.exists(temp_config_path):
                os.remove(temp_config_path)
                print(f"File di configurazione temporaneo rimosso.")

        else:
            print("ATTENZIONE: Nessun modello 'best' trovato. Salto la conversione in ONNX.")

    except FileNotFoundError as e:
        print(f"--- ERRORE: File non trovato durante la conversione ONNX: {e} ---")
    except subprocess.CalledProcessError as e:
        print(f"--- ERRORE durante l'esecuzione dello script di conversione ONNX ---")
        print(f"Return code: {e.returncode}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
    except Exception as e:
        print(f"--- ERRORE IMPREVISTO durante la conversione ONNX: {e} ---")

if __name__ == "__main__":
    main()