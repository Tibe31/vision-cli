import tensorflow as tf
import datetime
import os
import argparse
import numpy as np
import onnx
import shutil
import random
from pathlib import Path
from sklearn.utils import class_weight

# Importazione dei percorsi centralizzati
from config_paths import PATHS

from utils.config_loader import Config
from model.image_classification_model import ImageClassificationModel
from utils.utils import show_augmentations, calculate_auto_class_weights
from utils.callbacks import ModelCheckpointCallback
# Nota: per la classificazione gestiamo uno split dedicato (cartelle per classe)
# senza riutilizzare il perform_auto_split pensato per object detection.

# === PARSING ARGOMENTI ===
parser = argparse.ArgumentParser()
parser.add_argument('project_number', help='Numero del progetto (es. 1230)')
parser.add_argument('station_number', help='Numero della stazione (es. st1)')
parser.add_argument('--config', help='Nome del file di configurazione (default: config.yaml)', default='config.yaml')
args = parser.parse_args()

# === GESTIONE PERCORSI CENTRALIZZATA ===

# Percorsi artifact
artifact_root = os.path.join(PATHS["artifacts"], args.project_number, args.station_number)
os.makedirs(artifact_root, exist_ok=True)

# Path al file di configurazione
config_path = os.path.join(PATHS["data"], args.project_number, args.station_number, args.config)

# === CONFIG ===
config = Config(config_path)
print(f"[RIEPILOGO] Dimensione Immagine in Input: {config['model']['input_shape']}")
print(f"[RIEPILOGO] Numero Epoche: {config['epochs']}")
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# === Augmentations ===
train_augmentation_parameters = config['augmentation']['train']
val_augmentation_parameters = config['augmentation']['val']

# === Parametri ===
drop_rate = config['model']['dropout']
batch = config['batch_size']

# === Costruzione modello ===
if config['use_pretrained_model']:
    print(f"Carico modello preaddestrato da: {config['pretrained_model_path']}")
    model = tf.keras.models.load_model(config['pretrained_model_path'])
    for layer in model.layers:
        layer.trainable = True
else:
    print("Creo un nuovo modello da zero")
    model = ImageClassificationModel(config.cfg, drop_rate).build_model()
    print(model.summary())

# === CALLBACK & MODEL NAME ===
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
model_name = f"{batch}_{config['model']['input_shape'][0]}_{config['model']['input_shape'][1]}_{config['model']['input_shape'][2]}_{timestamp}"

checkpoint_dir = os.path.join(artifact_root, "models", model_name)
os.makedirs(checkpoint_dir, exist_ok=True)

callback_instance = ModelCheckpointCallback(
    checkpoint_filepath=checkpoint_dir,  # Directory per SavedModel
    monitor=config['monitor_metric'],
    mode=config['mode'],
    save_best_only=True,
    log_dir=os.path.join(artifact_root, "logs")
)
model_checkpoint_callback = callback_instance.get_callback()

# === Dataset path ===
dataset_root = os.path.join(PATHS["data"], args.project_number, args.station_number, "dataset")
data_root = os.path.join(PATHS["data"], args.project_number, args.station_number)

def perform_classification_auto_split(config):
    """
    Esegue lo split per dataset di classificazione organizzato in cartelle per classe
    (es: dataset/0, dataset/1, ...). Crea le cartelle train/val/test mantenendo la
    struttura per classe.
    """
    auto_cfg = config.get('auto_split', {}) or {}
    val_split = auto_cfg.get('val_split', 0.2)
    test_split = auto_cfg.get('test_split', 0.0)

    project_root = Path(PATHS["data"]) / args.project_number / args.station_number

    # Sorgente: se auto_split è abilitato ignora source_dir e usa sempre dataset/ del progetto
    source_root = project_root / "dataset"

    if not source_root.exists():
        raise FileNotFoundError(f"Cartella dataset non trovata: {source_root}")

    class_dirs = [d for d in source_root.iterdir() if d.is_dir()]
    if not class_dirs:
        raise FileNotFoundError(f"Nessuna cartella di classe trovata in {source_root}")

    project_root = Path(PATHS["data"]) / args.project_number / args.station_number
    # Forziamo tmp_split allo stesso livello di dataset e ignoriamo path assoluti configurati
    output_dir_name = auto_cfg.get('output_dir', 'tmp_split')
    if Path(output_dir_name).is_absolute():
        output_dir = project_root / 'tmp_split'
    else:
        output_dir = project_root / output_dir_name
    if output_dir.exists():
        shutil.rmtree(output_dir)

    splits = {
        "train": output_dir / "train",
        "val": output_dir / "val",
        "test": output_dir / "test",
    }
    for split_path in splits.values():
        split_path.mkdir(parents=True, exist_ok=True)

    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}

    for class_dir in class_dirs:
        images = [f for f in class_dir.iterdir() if f.is_file() and f.suffix.lower() in image_extensions]
        random.shuffle(images)  # primo shuffle
        random.shuffle(images)  # secondo shuffle per ridurre effetti di ordinamenti consecutivi

        num_images = len(images)
        num_val = int(num_images * val_split)
        num_test = int(num_images * test_split)
        if val_split > 0 and num_images > 0 and num_val == 0:
            num_val = 1
        num_train = num_images - num_val - num_test
        if num_train < 0:
            total_split = val_split + test_split
            num_train = 0
            num_val = int(num_images * (val_split / total_split)) if total_split > 0 else 0
            num_test = num_images - num_val

        # Piano di assegnazione randomizzato per evitare blocchi consecutivi simili
        plan = ["train"] * num_train + ["val"] * num_val + ["test"] * num_test
        random.shuffle(plan)

        split_assignments = {"train": [], "val": [], "test": []}
        for img_path, dest in zip(images, plan):
            split_assignments[dest].append(img_path)

        for split_name, file_list in split_assignments.items():
            dest_class_dir = splits[split_name] / class_dir.name
            dest_class_dir.mkdir(parents=True, exist_ok=True)
            for img_path in file_list:
                shutil.copy(img_path, dest_class_dir)

    return str(splits["train"]), str(splits["val"]), str(splits["test"])


if config['auto_split']['enabled']:
    print("Eseguo auto split del dataset (classificazione)...")
    train_dir, val_dir, test_dir = perform_classification_auto_split(config.cfg)
else:
    print("Uso directory già divise nel dataset...")
    train_dir = os.path.join(data_root, config[PATHS["training_conf_key"]])  # Es: "train"
    val_dir = os.path.join(data_root, config[PATHS["validation_conf_key"]])  # Es: "val"
    test_dir = None

train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(**train_augmentation_parameters)
val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(**val_augmentation_parameters)

# DEBUG: mostra i path
print(f"Train dir: {train_dir}")
print(f"Validation dir: {val_dir}")
if test_dir:
    print(f"Test dir: {test_dir}")

# === Class mode dinamico ===
if config['model']['num_classes'] == 2:
    class_mode = 'binary'
else:
    class_mode = 'categorical'

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=tuple(config['model']['input_shape'][:2]),
    batch_size=batch,
    class_mode=class_mode,
    shuffle=True
)

validation_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=tuple(config['model']['input_shape'][:2]),
    batch_size=batch,
    class_mode=class_mode,
    shuffle=False
)

# === Augmentation check ===
if config['show_augmentations']:
    show_augmentations(batch, train_generator)

# === Compilazione modello ===
lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    config['lr'],
    decay_rate=0.99,
    decay_steps=2000,
    staircase=False
)

if config['model']['num_classes'] == 2:
    loss = tf.keras.losses.BinaryCrossentropy(name='loss')
    metrics = [
        tf.keras.metrics.BinaryAccuracy(threshold=0.5),
        tf.keras.metrics.FalsePositives(),
        tf.keras.metrics.FalseNegatives(),
    ]
else:
    loss = tf.keras.losses.CategoricalCrossentropy(name='loss')
    metrics = [
        tf.keras.metrics.CategoricalAccuracy(),
    ]

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
    loss=loss,
    metrics=metrics
)


class_weights_cfg = config.cfg.get('class_weights', None)
class_weight_dict = None # Initialize to None

if class_weights_cfg and class_weights_cfg.get('enabled', False):
    print("[INFO] Calcolo automatico dei pesi delle classi abilitato.")
    class_weight_dict = calculate_auto_class_weights(train_generator)
else:
    print("[INFO] Calcolo dei pesi delle classi disabilitato.")
    class_weight_dict = None

# === Addestramento ===
history = model.fit(
    train_generator,
    epochs=config['epochs'],
    validation_data=validation_generator,
    class_weight=class_weight_dict,
    callbacks=[model_checkpoint_callback]
)

print("Addestramento completato.")
best_model_path = checkpoint_dir # Il callback salva direttamente in questa directory
print(f"Il miglior modello è stato salvato in: {best_model_path}")
print("Salvataggio del grafico di addestramento...")

# === Salvataggio grafico ===
import matplotlib.pyplot as plt

# Grafico accuracy
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
acc_key = 'binary_accuracy' if config['model']['num_classes'] == 2 else 'categorical_accuracy'
val_acc_key = f'val_{acc_key}'
plt.plot(history.history[acc_key], label='Training Accuracy')
plt.plot(history.history[val_acc_key], label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()

# Grafico loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.legend()

plot_path = os.path.join(artifact_root, "logs", f"training_history_{model_name}.png")
plt.savefig(plot_path)
print(f"Grafico salvato in: {plot_path}")

# === CONVERSIONE ONNX ===
import subprocess
import sys
import os

best_model_path = checkpoint_dir
if best_model_path and os.path.isdir(best_model_path):
    print("\n--- Inizio Conversione in ONNX ---")
    
    onnx_dir = os.path.join(artifact_root, "onnx_models")
    os.makedirs(onnx_dir, exist_ok=True)
    
    saved_model_name = os.path.basename(best_model_path)
    output_onnx_path = os.path.join(onnx_dir, f"{saved_model_name}.onnx")

    try:
        # Trova il percorso dell'eseguibile Python dell'ambiente target
        # Questo è un modo robusto per chiamare un eseguibile in un altro ambiente conda
        conda_prefix = os.environ.get("CONDA_PREFIX")
        if not conda_prefix:
            raise FileNotFoundError("Variabile d'ambiente CONDA_PREFIX non trovata. Esegui questo script da un ambiente Conda.")

        # Il path a python.exe dell'ambiente onnx_converter
        # Assumiamo che gli ambienti siano nella stessa directory radice "envs"
        target_python_exe = os.path.join(os.path.dirname(conda_prefix), "onnx_converter", "python.exe")

        if not os.path.exists(target_python_exe):
            # Se non trovato, potrebbe essere un ambiente base o una struttura diversa
            # Proviamo a cercare nella directory base di anaconda
            conda_base_prefix = os.path.join(os.path.dirname(os.path.dirname(conda_prefix)))
            target_python_exe = os.path.join(conda_base_prefix, "envs", "onnx_converter", "python.exe")
            if not os.path.exists(target_python_exe):
                 raise FileNotFoundError(f"Impossibile trovare python.exe per l'ambiente 'onnx_converter'. Cercato in {target_python_exe}")

        command = [
            target_python_exe,
            "-m", "tf2onnx.convert",
            "--saved-model", best_model_path,
            "--output", output_onnx_path
        ]
        
        print(f"Eseguo comando: {' '.join(command)}")

        result = subprocess.run(command, capture_output=True, text=True, check=True, shell=False)
        
        print("--- Log di Conversione ONNX ---")
        print(result.stdout)
        if result.stderr:
            print("--- Errori di Conversione ONNX ---")
            print(result.stderr)
        
        print(f"\nConversione ONNX completata. Modello salvato in: {output_onnx_path}")

        # --- AGGIUNTA METADATI AL MODELLO ONNX ---
        print("Aggiungo metadati di performance al modello ONNX...")
        best_loss = callback_instance.best_loss
        best_accuracy = callback_instance.best_accuracy

        if best_loss == np.Inf or best_accuracy == -np.Inf:
            print("ATTENZIONE: Metriche non valide, metadati non aggiunti.")
        else:
            onnx_model = onnx.load(output_onnx_path)
            onnx_model.metadata_props.append(onnx.StringStringEntryProto(key='best_val_loss', value=f'{best_loss:.4f}'))
            onnx_model.metadata_props.append(onnx.StringStringEntryProto(key='best_val_accuracy', value=f'{best_accuracy:.4f}'))
            onnx.save(onnx_model, output_onnx_path)
            print(f"Metadati aggiunti: best_val_loss={best_loss:.4f}, best_val_accuracy={best_accuracy:.4f}")

    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print("\n--- ERRORE durante la conversione ONNX ---")
        if isinstance(e, subprocess.CalledProcessError):
            print(f"Il comando ha restituito un codice di errore: {e.returncode}")
            print("--- STDOUT ---")
            print(e.stdout)
            print("--- STDERR ---")
            print(e.stderr)
        else: # FileNotFoundError
            print(f"Errore: {e}")
        print("\nControlla che l'ambiente 'onnx_converter' esista e che 'tf2onnx' sia installato.")

else:
    print("\nATTENZIONE: Nessun modello 'best' trovato. Salto la conversione in ONNX.")

# Stampa il percorso del modello salvato per lo script batch
print(f"BEST_MODEL_PATH:{checkpoint_dir}")