
import nncf
import openvino as ov
import torch
from torchvision import datasets, transforms
import os
import argparse
from pathlib import Path
import random

def get_input_size(model):
    """Reads the input size from the model."""
    input_shape = model.input(0).shape
    height = input_shape[2]
    width = input_shape[3]
    return height, width

from PIL import Image

class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.image_paths = []
        for ext in ('*.jpg', '*.jpeg', '*.png', '*.ppm', '*.bmp', '*.pgm', '*.tif', '*.tiff', '*.webp'):
            self.image_paths.extend(Path(data_dir).rglob(ext))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image

def main():
    parser = argparse.ArgumentParser(description="Quantize an OpenVINO model.")
    parser.add_argument("--model", required=True, help="Path to the OpenVINO model.xml file.")
    parser.add_argument("--val_dataset", required=True, help="Path to the validation dataset.")
    parser.add_argument("--output_dir", required=True, help="Directory to save the quantized model.")
    parser.add_argument("--model_name", required=True, help="Name of the model to use for the output file.")
    parser.add_argument("--max_val_images", type=int, default=500, help="Maximum number of validation images to use.")
    args = parser.parse_args()

    # Instantiate your uncompressed model
    core = ov.Core()
    model = core.read_model(args.model)

    # Get input size from the model
    height, width = get_input_size(model)

    # Provide validation part of the dataset to collect statistics needed for the compression algorithm
    transform = transforms.Compose([
        transforms.Resize((height, width)),
        transforms.ToTensor()
    ])
    
    val_dataset = ImageDataset(args.val_dataset, transform=transform)

    # Limit the number of validation images if the dataset is too large
    if len(val_dataset) > args.max_val_images:
        print(f"Validation dataset has {len(val_dataset)} images. Using a random subset of {args.max_val_images} images.")
        subset_indices = random.sample(range(len(val_dataset)), args.max_val_images)
        val_dataset = torch.utils.data.Subset(val_dataset, subset_indices)

    dataset_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1)

    # Step 1: Initialize transformation function
    def transform_fn(data_item):
        return data_item

    # Step 2: Initialize NNCF Dataset
    calibration_dataset = nncf.Dataset(dataset_loader, transform_fn)
    
    # Step 3: Run the quantization pipeline
    print("Starting quantization...")
    quantized_model = nncf.quantize(model, calibration_dataset)
    print("Quantization complete.")

    # Step 4: Save the quantized model
    os.makedirs(args.output_dir, exist_ok=True)
    output_model_path = os.path.join(args.output_dir, f"{args.model_name}_quantized.xml")

    ov.save_model(quantized_model, output_model_path)

    print(f"Quantized model saved to: {output_model_path}")

if __name__ == "__main__":
    main()
