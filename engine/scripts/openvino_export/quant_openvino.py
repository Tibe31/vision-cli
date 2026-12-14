
import argparse
import os
import random
import shutil
from pathlib import Path

import nncf
import openvino as ov
import torch
from torchvision import transforms


def get_input_size(model, model_layout):
    """Reads the input size from the model, handling dynamic shapes and different layouts."""
    # Get the first input parameter of the model
    input_parameter = model.get_parameters()[0]
    input_shape = input_parameter.get_partial_shape() # Get the PartialShape directly

    # Determine indices for Height and Width based on layout
    if model_layout == ov.Layout("NCHW"):
        H_idx, W_idx = 2, 3
    elif model_layout == ov.Layout("NHWC"):
        H_idx, W_idx = 1, 2
    else:
        # Fallback for unknown layouts, try to infer from shape
        if len(input_shape) == 4:
            if input_shape[3].is_static and input_shape[3].get_length() == 3: # Channels last (NHWC)
                H_idx, W_idx = 1, 2
            elif input_shape[1].is_static and input_shape[1].get_length() == 3: # Channels first (NCHW)
                H_idx, W_idx = 2, 3
            else: # Default to NHWC if heuristics fail
                print(f"Warning: Could not determine H/W indices from layout ({model_layout}) or shape heuristics. Defaulting to NHWC indices (1,2).")
                H_idx, W_idx = 1, 2
        else: # Default to NHWC for non-4D
            print(f"Warning: Could not determine H/W indices from layout ({model_layout}) for non-4D input. Defaulting to NHWC indices (1,2).")
            H_idx, W_idx = 1, 2


    # Check if the shape is fully static
    if input_shape.is_static:
        height = input_shape[H_idx].get_length()
        width = input_shape[W_idx].get_length()
        return height, width
    else:
        # If not fully static, try to get concrete values if they are defined
        h_dim = input_shape[H_idx]
        w_dim = input_shape[W_idx]

        height = None
        width = None

        if h_dim.is_static:
            height = h_dim.get_length()
        else:
            if h_dim.has_upper_bound:
                height = h_dim.get_max_length()
            else:
                print("Warning: Input height dimension is dynamic and has no upper bound. Using default 224.")
                height = 224

        if w_dim.is_static:
            width = w_dim.get_length()
        else:
            if w_dim.has_upper_bound:
                width = w_dim.get_max_length()
            else:
                print("Warning: Input width dimension is dynamic and has no upper bound. Using default 224.")
                width = 224

        if height is None or width is None:
            raise ValueError(f"Could not determine static height/width for dynamic input shape: {input_shape}. Please ensure your model has static input shapes or provide them explicitly.")

        print(f"Info: Model has dynamic input shape, using height={height}, width={width} for quantization.")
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


def yolo_preprocess(image, height, width):
    """Letterbox an RGB image like YOLO inference, returning a CHW tensor."""
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as F

    scale = min(height / image.height, width / image.width)
    resized_h = round(image.height * scale)
    resized_w = round(image.width * scale)
    tensor = F.to_tensor(image)
    tensor = F.resize(tensor, [resized_h, resized_w],
                      interpolation=InterpolationMode.BILINEAR, antialias=False)
    pad_h, pad_w = height - resized_h, width - resized_w
    top, left = round(pad_h / 2 - 0.1), round(pad_w / 2 - 0.1)
    return F.pad(tensor, [left, top, pad_w - left, pad_h - top], fill=114 / 255)


def main():
    parser = argparse.ArgumentParser(description="Quantize an OpenVINO model.")
    parser.add_argument("--model", required=True, help="Path to the OpenVINO model.xml file.")
    parser.add_argument("--val_dataset", required=True, help="Path to the validation dataset.")
    parser.add_argument("--output_dir", required=True, help="Directory to save the quantized model.")
    parser.add_argument("--model_name", required=True, help="Name of the model to use for the output file.")
    parser.add_argument("--output", type=Path, help="Exact destination .xml file (overrides the default name).")
    parser.add_argument("--max_val_images", type=int, default=500, help="Maximum number of validation images to use.")
    parser.add_argument("--backend", help="Model backend for matching calibration preprocessing.")
    parser.add_argument(
        "--normalization", choices=["imagenet", "zero_one"], default="imagenet",
        help="Calibration preprocessing: 'imagenet' = [0,1] + ImageNet mean/std "
             "(segmentation, RF-DETR); 'zero_one' = [0,1] only (classification, "
             "Ultralytics YOLO). Must match how the model is actually fed so INT8 "
             "statistics are collected on realistic inputs.",
    )
    args = parser.parse_args()

    # Guard against an empty/missing calibration path. argparse's required=True
    # still accepts an empty string, and Path("") resolves to "." — which would
    # make ImageDataset recursively scan the current working directory and
    # calibrate on whatever images happen to live there.
    if not args.val_dataset or not Path(args.val_dataset).is_dir():
        raise SystemExit(
            f"Calibration dataset directory not found: {args.val_dataset!r}. "
            "INT8 quantization needs a folder of real validation images."
        )

    # Instantiate your uncompressed model
    core = ov.Core()
    model = core.read_model(args.model)

    # Determine model input layout (NCHW or NHWC)
    input_tensor = model.input(0)
    input_shape = input_tensor.get_partial_shape()

    # Safely try to get explicit layout, if available
    model_layout = ov.Layout() # Initialize with an empty layout
    try:
        if hasattr(input_tensor, 'layout'): # Check if the attribute exists
            model_layout = input_tensor.layout
            if not model_layout.empty:
                print(f"Detected explicit model layout: {model_layout}")
        else:
            print("Warning: 'layout' attribute not found on input tensor. Relying on shape heuristics.")
    except AttributeError:
        # This catch block might be redundant due to hasattr, but good for safety
        print("Warning: AttributeError when accessing 'layout' attribute. Relying on shape heuristics.")
        pass # model_layout is already ov.Layout() (empty)

    # If layout is still empty (either not present or explicitly empty), try to infer it
    if model_layout.empty:
        print(f"Warning: Model layout not explicitly defined. Attempting to infer from shape: {input_shape}.")
        if len(input_shape) == 4:
            # Heuristic: if 4D and last dim is 3 (channels), assume NHWC
            if input_shape[3].is_static and input_shape[3].get_length() == 3:
                model_layout = ov.Layout("NHWC")
                print("Inferred NHWC layout based on shape heuristic (channels last).")
            # Heuristic: if 4D and second dim is 3 (channels), assume NCHW
            elif input_shape[1].is_static and input_shape[1].get_length() == 3:
                model_layout = ov.Layout("NCHW")
                print("Inferred NCHW layout based on shape heuristic (channels first).")
            else:
                # Default fallback if inference fails.
                model_layout = ov.Layout("NHWC") # Default to NHWC if heuristics fail for 4D
                print("Could not infer layout from shape for 4D input. Defaulting to NHWC. This might lead to issues for NCHW models.")
        else:
            model_layout = ov.Layout("NHWC") # Default for non-4D inputs, or if other heuristics fail
            print(f"Could not infer layout from non-4D input shape ({len(input_shape)}D). Defaulting to NHWC. This might lead to issues.")


    # Get input size from the model, passing the determined layout
    height, width = get_input_size(model, model_layout)

    # Provide validation part of the dataset to collect statistics needed for the
    # compression algorithm. The preprocessing must match how the model is fed at
    # inference (see --normalization): ToTensor already yields [0, 1]; ImageNet
    # mean/std is added only for models trained with it (segmentation, RF-DETR).
    IMAGE_NET_MEAN = [0.485, 0.456, 0.406]
    IMAGE_NET_STD = [0.229, 0.224, 0.225]
    if args.backend in {"object_detection", "yolo_segmentation"}:
        def transform(image):
            tensor = yolo_preprocess(image, height, width)
            return tensor.permute(1, 2, 0) if model_layout == ov.Layout("NHWC") else tensor
    else:
        if args.backend in {"object_detection_rfdetr", "rfdetr_segmentation"}:
            # RF-DETR resizes a float tensor without antialiasing, not a PIL image.
            transform_list = [transforms.ToTensor(),
                              transforms.Resize((height, width), antialias=False)]
        else:
            transform_list = [transforms.Resize((height, width)), transforms.ToTensor()]
        if args.normalization == "imagenet":
            print("Calibration normalization: [0,1] + ImageNet mean/std.")
            transform_list.append(transforms.Normalize(mean=IMAGE_NET_MEAN, std=IMAGE_NET_STD))
        else:
            print("Calibration normalization: [0,1] only (no ImageNet mean/std).")
        if model_layout == ov.Layout("NHWC"):
            transform_list.append(lambda x: x.permute(1, 2, 0))
        transform = transforms.Compose(transform_list)

    val_dataset = ImageDataset(args.val_dataset, transform=transform)
    if len(val_dataset) == 0:
        raise SystemExit(
            f"No calibration images found in {args.val_dataset!r}. "
            "INT8 quantization needs real validation images."
        )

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

    if args.backend in {"object_detection_rfdetr", "rfdetr_segmentation"}:
        import numpy as np

        reference = core.compile_model(model, "CPU")
        candidate = core.compile_model(quantized_model, "CPU")
        counts = [0, 0]
        for index in range(min(3, len(val_dataset))):
            sample = np.asarray(val_dataset[index])[None]
            for position, compiled in enumerate((reference, candidate)):
                outputs = compiled([sample])
                logits = next(np.asarray(value) for value in outputs.values()
                              if np.asarray(value).ndim == 3 and np.asarray(value).shape[-1] > 4)
                counts[position] += int((logits > 0).sum())
        print(f"[INFO] RF-DETR OpenVINO INT8 check: FP16 {counts[0]} confident scores, "
              f"INT8 {counts[1]} (up to 3 images).")
        if counts[0] >= 3 and counts[1] < max(1, counts[0] // 4):
            raise SystemExit("RF-DETR OpenVINO INT8 lost most detections on calibration images; "
                             "the quantized model was not saved. Use FP16 or more representative images.")

    # Step 4: Save the quantized model
    os.makedirs(args.output_dir, exist_ok=True)
    output_model_path = str(args.output or Path(args.output_dir) / f"{args.model_name}_quantized.xml")

    ov.save_model(quantized_model, output_model_path)
    metadata = Path(args.model).with_suffix(".json")
    if metadata.is_file():
        shutil.copy2(metadata, Path(output_model_path).with_suffix(".json"))

    print(f"Quantized model saved to: {output_model_path}")

if __name__ == "__main__":
    main()
