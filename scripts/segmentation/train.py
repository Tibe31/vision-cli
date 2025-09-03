import os
import sys
import yaml
import argparse
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

# Ensure project root is in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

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
    config_path = os.path.join(project_root, "ai-data", "data", args.commessa, args.modello, "config.yaml")
    output_dir = os.path.join(project_root, "ai-data", "artifacts", args.commessa, args.modello, "models")
    dataset_root = os.path.join(project_root, "ai-data", "data", args.commessa, args.modello, "dataset")
    os.makedirs(output_dir, exist_ok=True)

    config = load_config(config_path)
    print(f"Configuration loaded from {config_path}")
    print(f"[RIEPILOGO] Dimensione Immagine in Input: {config['model']['input_size']}")
    print(f"[RIEPILOGO] Numero Epoche: {config['training']['epochs']}")

    # --- Dataset Handling ---
    if config.get('auto_split', {}).get('enabled', False):
        print("Auto-split enabled. Preparing to split dataset...")
        # The dataset_root is passed to the function to construct absolute paths
        split_dataset(config, dataset_root)
    else:
        print("Uso directory già divise nel dataset...")
        train_dir = os.path.join(dataset_root, config['train_dir'])  # Es: "train"
        val_dir = os.path.join(dataset_root, config['val_dir'])      # Es: "val"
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
    checkpoint_callback = ModelCheckpoint(
        monitor=output_cfg.get('monitor', 'valid_loss'),
        dirpath=output_dir,
        filename=output_cfg.get('checkpoint_name', 'best_model_{epoch}-{valid_loss:.2f}'),
        save_top_k=output_cfg.get('save_top_k', 1),
        mode=output_cfg.get('mode', 'min'),
        verbose=True,
    )

    # --- Trainer ---
    trainer_cfg = config['training']
    trainer = pl.Trainer(
        max_epochs=trainer_cfg.get('epochs', 50),
        callbacks=[checkpoint_callback],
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
            # per aggiungerci il percorso del modello appena addestrato.
            temp_config_path = None
            with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.yaml') as tmp_f:
                # Aggiungi la sezione 'inference' necessaria allo script di conversione
                config['inference'] = {
                    # Lo script di conversione si aspetta un path relativo alla root del progetto
                    'model_path': os.path.relpath(best_model_path, project_root)
                }
                yaml.dump(config, tmp_f)
                temp_config_path = tmp_f.name
            
            print(f"Configurazione temporanea creata in: {temp_config_path}")

            # 2. Definisci i percorsi per lo script di conversione
            convert_script_path = os.path.join(project_root, "ai-engine", "scripts", "segmentation", "onnx", "convert_to_onnx.py")
            final_output_dir = os.path.join(project_root, "ai-data", "artifacts", args.commessa, args.modello, "onnx_models")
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