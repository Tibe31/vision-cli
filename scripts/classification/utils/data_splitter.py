import shutil
import random
from pathlib import Path
from config_paths import PATHS
import os

def perform_auto_split(config, args):
    if not config['auto_split']['enabled']:
        return config[PATHS["training_conf_key"]], config[PATHS["validation_conf_key"]], config[PATHS["testing_conf_key"]]

    base_dir = os.path.join(PATHS["data"], args.project_number, args.station_number)
    source_dir = base_dir / Path(config['auto_split']['source_dir'])
    output_dir = base_dir / Path(config['auto_split']['output_dir'])
    val_split = config['auto_split']['val_split']
    test_split = config['auto_split'].get('test_split', 0.0)  # default 0 se non specificato

    train_dir = output_dir / config[PATHS["training_conf_key"]]
    val_dir = output_dir / config[PATHS["validation_conf_key"]]      
    test_dir = output_dir / config[PATHS["testing_conf_key"]]

    # Ricrea la struttura delle cartelle
    if output_dir.exists():
        shutil.rmtree(output_dir)
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)

    class_dirs = [d for d in source_dir.iterdir() if d.is_dir()]
    class_counts = {}

    # Conta immagini per ogni classe
    for class_dir in class_dirs:
        class_counts[class_dir.name] = len(list(class_dir.glob("*")))

    # Trova numero minimo di immagini tra le classi
    min_images = min(class_counts.values())
    num_val_per_class = int(min_images * val_split)
    num_test_per_class = int(min_images * test_split)

    for class_dir in class_dirs:
        images = list(class_dir.glob("*"))
        random.shuffle(images)

        val_imgs = images[:num_val_per_class]
        test_imgs = images[num_val_per_class:num_val_per_class + num_test_per_class]
        train_imgs = images[num_val_per_class + num_test_per_class:]

        for subset_dir, subset_imgs in [
            (train_dir, train_imgs), (val_dir, val_imgs), (test_dir, test_imgs)
        ]:
            class_subdir = subset_dir / class_dir.name
            class_subdir.mkdir(parents=True, exist_ok=True)
            for img_path in subset_imgs:
                shutil.copy(img_path, class_subdir)

    print(f"Split completato: {num_val_per_class} val, {num_test_per_class} test immagini per classe.")
    return str(train_dir), str(val_dir), str(test_dir)
