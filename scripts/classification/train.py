"""Classification training entry point.

Trains a MobileNet-based image classifier using the configuration defined in a
project's ``config.yaml`` file.  All paths are resolved through the central
``config_paths`` module so the script works independently of the working directory.

Usage::

    conda activate classification
    python train.py <project_number> <station_number> [--config config.yaml]
"""

import argparse
import datetime
import os
import random
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from config_paths import PATHS
from model.image_classification_model import ImageClassificationModel
from onnx_utils import add_onnx_metadata
from utils.callbacks import ModelCheckpointCallback
from utils.config_loader import Config
from utils.utils import calculate_auto_class_weights, show_augmentations


def parse_args() -> Namespace:
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(description="Train a MobileNet image classifier.")
    parser.add_argument('project_number', help='Project number (e.g. 1230)')
    parser.add_argument('station_number', help='Station identifier (e.g. st1)')
    parser.add_argument(
        '--config',
        help='Config filename inside the station data folder (default: config.yaml)',
        default='config.yaml',
    )
    return parser.parse_args()


def perform_classification_auto_split(
    cfg: dict,
    project_number: str,
    station_number: str,
) -> tuple[str, str, str]:
    """Split a class-folder dataset into train / val / test sub-directories.

    Expects the dataset to be organised as::

        dataset/
            <class_0>/
            <class_1>/
            ...

    Creates a ``tmp_split/`` directory at the same level with ``train/``,
    ``val/`` and ``test/`` sub-directories preserving the class structure.

    Args:
        cfg: Raw config dict (``Config.cfg``).
        project_number: Project identifier string.
        station_number: Station identifier string.

    Returns:
        Tuple of ``(train_dir, val_dir, test_dir)`` absolute path strings.

    Raises:
        FileNotFoundError: If the dataset or class directories are missing.
    """
    auto_cfg = cfg.get('auto_split', {}) or {}
    val_split: float = auto_cfg.get('val_split', 0.2)
    test_split: float = auto_cfg.get('test_split', 0.0)

    project_root = Path(PATHS["data"]) / project_number / station_number
    source_root = project_root / "dataset"

    if not source_root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {source_root}")

    class_dirs = [d for d in source_root.iterdir() if d.is_dir()]
    if not class_dirs:
        raise FileNotFoundError(f"No class sub-folders found in {source_root}")

    output_dir_name: str = auto_cfg.get('output_dir', 'tmp_split')
    output_dir = (
        project_root / 'tmp_split'
        if Path(output_dir_name).is_absolute()
        else project_root / output_dir_name
    )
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
        images = [
            f for f in class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in image_extensions
        ]
        random.shuffle(images)

        num_images = len(images)
        num_val = max(int(num_images * val_split), 1) if val_split > 0 and num_images > 0 else 0
        num_test = int(num_images * test_split)
        num_train = max(num_images - num_val - num_test, 0)

        plan = ["train"] * num_train + ["val"] * num_val + ["test"] * num_test
        random.shuffle(plan)

        split_assignments: dict[str, list] = {"train": [], "val": [], "test": []}
        for img_path, dest in zip(images, plan):
            split_assignments[dest].append(img_path)

        for split_name, file_list in split_assignments.items():
            dest_class_dir = splits[split_name] / class_dir.name
            dest_class_dir.mkdir(parents=True, exist_ok=True)
            for img_path in file_list:
                shutil.copy(img_path, dest_class_dir)

    return str(splits["train"]), str(splits["val"]), str(splits["test"])


def main(args: Namespace) -> None:
    """Run the full classification training pipeline.

    Args:
        args: Parsed CLI arguments (project_number, station_number, config).
    """
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

    artifact_root = os.path.join(PATHS["artifacts"], args.project_number, args.station_number)
    os.makedirs(artifact_root, exist_ok=True)

    config_path = os.path.join(
        PATHS["data"], args.project_number, args.station_number, args.config
    )
    config = Config(config_path)

    print(f"[RIEPILOGO] Dimensione Immagine in Input: {config['model']['input_shape']}")
    print(f"[RIEPILOGO] Numero Epoche: {config['epochs']}")

    train_augmentation_parameters = config['augmentation']['train']
    val_augmentation_parameters = config['augmentation']['val']
    batch: int = config['batch_size']

    if config['use_pretrained_model']:
        print(f"Carico modello preaddestrato da: {config['pretrained_model_path']}")
        model = tf.keras.models.load_model(config['pretrained_model_path'])
        for layer in model.layers:
            layer.trainable = True
    else:
        print("Creo un nuovo modello da zero")
        model = ImageClassificationModel(config.cfg).build_model()
        print(model.summary())

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = (
        f"{batch}_{config['model']['input_shape'][0]}_"
        f"{config['model']['input_shape'][1]}_"
        f"{config['model']['input_shape'][2]}_{timestamp}"
    )

    checkpoint_dir = os.path.join(artifact_root, "models", model_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    callback_instance = ModelCheckpointCallback(
        checkpoint_filepath=checkpoint_dir,
        monitor=config['monitor_metric'],
        mode=config['mode'],
        save_best_only=True,
        log_dir=os.path.join(artifact_root, "logs"),
    )
    model_checkpoint_callback = callback_instance.get_callback()

    data_root = os.path.join(PATHS["data"], args.project_number, args.station_number)

    if config['auto_split']['enabled']:
        print("Eseguo auto split del dataset (classificazione)...")
        train_dir, val_dir, test_dir = perform_classification_auto_split(
            config.cfg, args.project_number, args.station_number
        )
    else:
        print("Uso directory già divise nel dataset...")
        train_dir = os.path.join(data_root, config[PATHS["training_conf_key"]])
        val_dir = os.path.join(data_root, config[PATHS["validation_conf_key"]])
        test_dir = None

    print(f"Train dir: {train_dir}")
    print(f"Validation dir: {val_dir}")
    if test_dir:
        print(f"Test dir: {test_dir}")

    if config['model']['num_classes'] == 2:
        class_mode = 'binary'
    else:
        class_mode = 'categorical'

    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(**train_augmentation_parameters)
    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(**val_augmentation_parameters)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=tuple(config['model']['input_shape'][:2]),
        batch_size=batch,
        class_mode=class_mode,
        shuffle=True,
    )
    validation_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=tuple(config['model']['input_shape'][:2]),
        batch_size=batch,
        class_mode=class_mode,
        shuffle=False,
    )

    if config['show_augmentations']:
        show_augmentations(batch, train_generator)

    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        config['lr'],
        decay_rate=0.99,
        decay_steps=2000,
        staircase=False,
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
        metrics = [tf.keras.metrics.CategoricalAccuracy()]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
        loss=loss,
        metrics=metrics,
    )

    class_weights_cfg = config.cfg.get('class_weights', None)
    if class_weights_cfg and class_weights_cfg.get('enabled', False):
        print("[INFO] Calcolo automatico dei pesi delle classi abilitato.")
        class_weight_dict = calculate_auto_class_weights(train_generator)
    else:
        print("[INFO] Calcolo dei pesi delle classi disabilitato.")
        class_weight_dict = None

    history = model.fit(
        train_generator,
        epochs=config['epochs'],
        validation_data=validation_generator,
        class_weight=class_weight_dict,
        callbacks=[model_checkpoint_callback],
    )

    print("Addestramento completato.")
    print(f"Il miglior modello è stato salvato in: {checkpoint_dir}")
    print("Salvataggio del grafico di addestramento...")

    acc_key = 'binary_accuracy' if config['model']['num_classes'] == 2 else 'categorical_accuracy'
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(history.history[acc_key], label='Training Accuracy')
    plt.plot(history.history[f'val_{acc_key}'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.legend()

    plot_path = os.path.join(artifact_root, "logs", f"training_history_{model_name}.png")
    plt.savefig(plot_path)
    print(f"Grafico salvato in: {plot_path}")

    # ONNX conversion
    if os.path.isdir(checkpoint_dir):
        print("\n--- Inizio Conversione in ONNX ---")
        onnx_dir = os.path.join(artifact_root, "onnx_models")
        os.makedirs(onnx_dir, exist_ok=True)

        saved_model_name = os.path.basename(checkpoint_dir)
        output_onnx_path = os.path.join(onnx_dir, f"{saved_model_name}.onnx")

        try:
            conda_prefix = os.environ.get("CONDA_PREFIX")
            if not conda_prefix:
                raise FileNotFoundError(
                    "CONDA_PREFIX not set. Run this script from a Conda environment."
                )

            target_python_exe = os.path.join(
                os.path.dirname(conda_prefix), "onnx_converter", "python.exe"
            )
            if not os.path.exists(target_python_exe):
                conda_base_prefix = os.path.join(
                    os.path.dirname(os.path.dirname(conda_prefix))
                )
                target_python_exe = os.path.join(
                    conda_base_prefix, "envs", "onnx_converter", "python.exe"
                )
                if not os.path.exists(target_python_exe):
                    raise FileNotFoundError(
                        f"python.exe for 'onnx_converter' env not found. "
                        f"Last search path: {target_python_exe}"
                    )

            command = [
                target_python_exe, "-m", "tf2onnx.convert",
                "--saved-model", checkpoint_dir,
                "--output", output_onnx_path,
            ]
            print(f"Eseguo comando: {' '.join(command)}")
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            print(result.stdout)
            if result.stderr:
                print(result.stderr)
            print(f"Conversione ONNX completata. Modello salvato in: {output_onnx_path}")

            best_loss = callback_instance.best_loss
            best_accuracy = callback_instance.best_accuracy
            if best_loss != np.Inf and best_accuracy != -np.Inf:
                metadata = {
                    "best_val_loss": f"{best_loss:.4f}",
                    "best_val_accuracy": f"{best_accuracy:.4f}",
                }
                if add_onnx_metadata(output_onnx_path, metadata, logger=print):
                    print(
                        f"Metadati aggiunti: best_val_loss={best_loss:.4f}, "
                        f"best_val_accuracy={best_accuracy:.4f}"
                    )
            else:
                print("ATTENZIONE: Metriche non valide, metadati non aggiunti.")

        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            print("\n--- ERRORE durante la conversione ONNX ---")
            if isinstance(exc, subprocess.CalledProcessError):
                print(f"Return code: {exc.returncode}")
                print(exc.stdout)
                print(exc.stderr)
            else:
                print(f"Errore: {exc}")
            print("Verifica che l'ambiente 'onnx_converter' esista con 'tf2onnx' installato.")
    else:
        print("\nATTENZIONE: Modello non trovato. Salto la conversione in ONNX.")

    print(f"BEST_MODEL_PATH:{checkpoint_dir}")


if __name__ == "__main__":
    main(parse_args())
