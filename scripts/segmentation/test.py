import os
import sys
import glob
import yaml
import argparse
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

# Ensure project root is in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config_paths import PATHS
from segmentation.src.models.unet import SegmentationModels


def run_inference(chunks, batch_size, model, resize_size, threshold):
    """
    Run inference on a list of images (chunks) using the given model.
    """
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.Resize(resize_size),
        ]
    )
    outputs = []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        if transform:
            batch_tensor = torch.stack([transform(image) for image in batch])
        with torch.no_grad():
            output = model(batch_tensor.to(device))
        output = output.sigmoid()
        if len(output.shape) == 4:
            output_binary = output[:, 0].cpu().numpy()
        else:
            output_binary = output.cpu().numpy()
        
        output_binary[output_binary > threshold] = 1
        output_binary[output_binary <= threshold] = 0
        outputs.append(output_binary)
    return outputs

def predict_folder(model, images_path, outputs_path, resize_size, threshold, batch_size=1):
    """
    Run inference on all images in a folder and save the predicted masks.
    """
    os.makedirs(outputs_path, exist_ok=True)
    image_files = glob.glob(os.path.join(images_path, "*.png"))
    print(f"[INFO] Trovate {len(image_files)} immagini da processare in {images_path}")
    for image_path in image_files:
        try:
            image = Image.open(image_path).convert("RGB")
            image = np.array(image)
            # run_inference expects a list of images
            batch_outputs = run_inference([image], batch_size, model, resize_size, threshold)
            # Extract the single mask from the list
            output_binary = batch_outputs[0][0]
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            output_filename = os.path.join(outputs_path, f"{base_name}_prediction.png")
            output_image = Image.fromarray((output_binary * 255).astype(np.uint8))
            output_image.save(output_filename)
            print(f"[INFO] Processata {image_path} -> {output_filename}")
        except Exception as e:
            print(f"[ERRORE] Impossibile processare l'immagine {image_path}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Segmentation prediction script.")
    parser.add_argument('commessa', type=str, help='Commessa ID')
    parser.add_argument('modello', type=str, help='Modello name')
    parser.add_argument('images_path', type=str, help='Path to the directory of test images.')
    parser.add_argument('outputs_path', type=str, help='Path to the directory for output masks.')
    parser.add_argument('model_dir', type=str, help='Path to the directory containing the trained model checkpoint.')
    parser.add_argument('--threshold', type=float, default=0.5, help='Mask threshold (0-1).')
    args = parser.parse_args()

    # --- Add the informational message ---
    print("-" * 60)
    print("INFO: Prima di testare, assicurati che tutti i file '.ckpt' del modello siano nella directory corretta.")
    print(f"Lo script cercherà i modelli in: {args.model_dir}")
    print("-" * 60)
    # ---

    # --- Load Config ---
    config_path = os.path.join(PATHS["data"], args.commessa, args.modello, 'config.yaml')
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"[ERRORE] File di configurazione non trovato: {config_path}")
        sys.exit(1)

    model_cfg = config.get("model", {})
    resize_size = tuple(model_cfg.get('input_size', (512, 512)))

    # --- Load Model ---
    try:
        from shared_utils import select_model_interactively

        model_ckpt_path = select_model_interactively(args.model_dir, '.ckpt')
        if not model_ckpt_path:
            sys.exit(0)

        model = SegmentationModels.load_from_checkpoint(
            model_ckpt_path,
            arch=model_cfg.get("architecture", "fpn"),
            encoder_name=model_cfg.get("backbone", "resnet34"),
            in_channels=model_cfg.get("in_channels", 3),
            out_classes=model_cfg.get("out_classes", 1),
        )
        model.eval()
    except Exception as e:
        print(f"[ERRORE] Impossibile caricare il modello: {e}")
        sys.exit(1)

    # --- Run Prediction ---
    print(f"[INFO] Esecuzione della predizione sulla cartella: {args.images_path}")
    predict_folder(model, args.images_path, args.outputs_path, resize_size, args.threshold)
    print("[INFO] Predizione completata.")
