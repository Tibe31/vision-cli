import os
import sys

import torch

# Add the parent directory to Python path to import src module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.unet import SegmentationModels
from src.utils.dataset_utils import load_config

# Project root should be the parent of 'ai-engine'
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

import argparse

# === Get config path from arguments ===
parser = argparse.ArgumentParser(description="Convert a segmentation model to ONNX format.")
parser.add_argument('--config', type=str, required=True, help='Path to the project config file (e.g., data/1870/st1_seg/config.yaml)')
parser.add_argument('--output_dir', type=str, required=True, help='Directory to save the exported ONNX model.')
args = parser.parse_args()

CONFIG_PATH = args.config

# === Read model dimensions from config YAML ===
config = load_config(CONFIG_PATH)

# Get model parameters from config
model_cfg = config['model']
ENCODER = model_cfg.get('backbone', 'resnet34')
ARCH = model_cfg.get('architecture', 'fpn')
IN_CHANNELS = model_cfg.get('in_channels', 3)

ENCODER_WEIGHTS = "imagenet"
DEVICE = "cpu"  # or "cuda" if you want

resize = model_cfg['input_size']
TARGET_HEIGHT, TARGET_WIDTH = resize

# === Create output directory and define ONNX model path ===
# The filename reflects the actual architecture/backbone from config (it used
# to be hardcoded to "unet_resnet34" regardless of the trained model).
os.makedirs(args.output_dir, exist_ok=True)
onnx_filename = f"{ARCH}_{ENCODER}_{TARGET_HEIGHT}x{TARGET_WIDTH}_fixed.onnx"
ONNX_MODEL_NAME = os.path.join(args.output_dir, onnx_filename)

# === Load Lightning model checkpoint path from config ===
# The training script writes an absolute path; a relative one (legacy configs)
# is resolved against the repository root.
model_path_from_config = config['inference']['model_path']
if os.path.isabs(model_path_from_config):
    ckpt_path = model_path_from_config
else:
    ckpt_path = os.path.join(project_root, model_path_from_config)

# === Load LightningModule ===
"""
Loads the PyTorch Lightning model from checkpoint and extracts the pure torch.nn.Module for ONNX export.
"""
lightning_model = SegmentationModels.load_from_checkpoint(
    ckpt_path,
    arch=ARCH,
    encoder_name=ENCODER,
    in_channels=IN_CHANNELS,
    out_classes=1,
    activation="sigmoid"
)
lightning_model.eval()

# === Extract pure torch model ===
"""
Get the underlying torch.nn.Module from the Lightning model for ONNX export.
"""
torch_model = lightning_model.model
torch_model.eval()
torch_model.to(DEVICE)

# === Prepare dummy input ===
"""
Create a dummy input tensor with the correct shape for ONNX export.
Batch size is dynamic, height and width are fixed from config.
"""
dummy_input = torch.randn(1, 3, TARGET_HEIGHT, TARGET_WIDTH, device=DEVICE)

# Only batch dimension is dynamic for flexibility.
dynamic_axes = {
     "input": {0: "batch_size"},
     "output": {0: "batch_size"},
}

# === Export to ONNX ===
"""
Export the torch model to ONNX format with fixed height/width and dynamic batch size.
"""
torch.onnx.export(
    torch_model,           # Only the pure torch model!
    dummy_input,
    ONNX_MODEL_NAME,
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes=dynamic_axes,
)

print(f"SUCCESS: Model with fixed size ({TARGET_HEIGHT}x{TARGET_WIDTH}) exported as {ONNX_MODEL_NAME}")
