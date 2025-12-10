import shutil
import random
from pathlib import Path
from config_paths import PATHS
import os

def perform_auto_split(config, args):
    """
    Performs automatic splitting of an object detection dataset into training, validation, and test sets.
    
    This function is designed for object detection datasets that are structured with
    separate 'images' and 'labels' folders. It reads the source images and their
    corresponding .txt label files, shuffles them, and copies them into new
    'train', 'val', and 'test' directories according to the specified split ratios.

    The final directory structure will be:
    <output_dir>/
        train/
            images/
            labels/
        val/
            images/
            labels/
        test/
            images/
            labels/
    """
    auto_split_config = config.get('auto_split', {})
    if not auto_split_config.get('enabled'):
        # If auto_split is not enabled, return the paths from config as before.
        return (
            config.get(PATHS["training_conf_key"]),
            config.get(PATHS["validation_conf_key"]),
            config.get(PATHS["testing_conf_key"]),
        )

    # --- Setup Paths ---
    project_root = Path(PATHS["data"]) / args.project_number / args.station_number
    
    # Source directories are assumed to be in a 'dataset' subfolder.
    source_images_dir = project_root / "dataset" / "images"
    source_labels_dir = project_root / "dataset" / "labels"

    # Output directory for the split dataset
    output_dir = project_root / auto_split_config.get('output_dir', 'tmp_split')

    if not source_images_dir.is_dir():
        print(f"ERRORE: La cartella sorgente delle immagini non è stata trovata in {source_images_dir}")
        raise FileNotFoundError(f"Source images directory not found: {source_images_dir}")
    if not source_labels_dir.is_dir():
        print(f"AVVISO: La cartella sorgente delle etichette non è stata trovata in {source_labels_dir}. Verranno splittate solo le immagini.")

    # --- Create Destination Directories ---
    if output_dir.exists():
        print(f"Pulizia della directory di output esistente: {output_dir}")
        shutil.rmtree(output_dir)
    
    train_images_dir = output_dir / "train" / "images"
    train_labels_dir = output_dir / "train" / "labels"
    val_images_dir = output_dir / "val" / "images"
    val_labels_dir = output_dir / "val" / "labels"
    test_images_dir = output_dir / "test" / "images"
    test_labels_dir = output_dir / "test" / "labels"

    for d in [train_images_dir, train_labels_dir, val_images_dir, val_labels_dir, test_images_dir, test_labels_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # --- Get and Shuffle Image Files ---
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif']
    all_images = [f for f in source_images_dir.iterdir() if f.is_file() and f.suffix.lower() in image_extensions]
    random.shuffle(all_images)
    
    # --- Calculate Split Sizes ---
    num_images = len(all_images)
    val_split = auto_split_config.get('val_split', 0.1)
    test_split = auto_split_config.get('test_split', 0.0)
    
    num_val = int(num_images * val_split)
    num_test = int(num_images * test_split)
    
    # Ensure at least one image is in validation if val_split > 0 and images exist
    if val_split > 0 and num_images > 0 and num_val == 0:
        num_val = 1
        
    num_train = num_images - num_val - num_test

    if num_train < 0:
        print("ATTENZIONE: La somma di val_split e test_split è maggiore di 1. Ricalcolo gli split.")
        num_train = 0
        total_split = val_split + test_split
        num_val = int(num_images * (val_split / total_split)) if total_split > 0 else 0
        num_test = num_images - num_val

    # --- Split Image List ---
    train_imgs = all_images[:num_train]
    val_imgs = all_images[num_train:num_train + num_val]
    test_imgs = all_images[num_train + num_val:]

    # --- Copy Files to Destination ---
    def copy_files(image_list, dest_img_dir, dest_lbl_dir):
        copied_count = 0
        for img_path in image_list:
            try:
                # Copy image
                shutil.copy(img_path, dest_img_dir)
                # Find and copy corresponding label file
                label_path = source_labels_dir / f"{img_path.stem}.txt"
                if label_path.exists():
                    shutil.copy(label_path, dest_lbl_dir)
                copied_count += 1
            except Exception as e:
                print(f"ERRORE: Impossibile copiare il file {img_path}. Errore: {e}")
        return copied_count

    print(f"Copia di {len(train_imgs)} file di training...")
    train_count = copy_files(train_imgs, train_images_dir, train_labels_dir)
    
    print(f"Copia di {len(val_imgs)} file di validazione...")
    val_count = copy_files(val_imgs, val_images_dir, val_labels_dir)
    
    test_count = 0
    if test_imgs:
        print(f"Copia di {len(test_imgs)} file di test...")
        test_count = copy_files(test_imgs, test_images_dir, test_labels_dir)

    print(f"Split completato: {train_count} train, {val_count} val, {test_count} test immagini copiate.")
    
    # Return the absolute paths to the image directories for the data.yaml
    return str(train_images_dir.resolve()), str(val_images_dir.resolve()), str(test_images_dir.resolve())
