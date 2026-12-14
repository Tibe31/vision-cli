import argparse
import glob
import os
import sys

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms

# Ensure project root is in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config_paths import project_config_path
from inference_timing import InferenceTimings, synchronized_time
from segmentation.src.models.unet import SegmentationModels

# ---------------------------------------------------------------------------
# PyTorch inference
# ---------------------------------------------------------------------------

def input_transform(resize_size):
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.Resize(resize_size),
    ])


def run_inference_pytorch(chunks, batch_size, model, resize_size, threshold, boundaries=None,
                          device=None):
    """
    Run inference on a list of numpy images using the PyTorch model.
    resize_size: (H, W)
    Returns list of probability maps, each shape (H_model, W_model).
    """
    transform = input_transform(resize_size)
    outputs = []
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = model.to(device)
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        batch_tensor = torch.stack([transform(image) for image in batch]).to(device)
        if boundaries is not None:
            boundaries.append(synchronized_time(device))
        with torch.no_grad():
            output = model(batch_tensor)
        if boundaries is not None:
            boundaries.append(synchronized_time(device))
        output_prob = output.sigmoid()
        output_prob = output_prob[:, 0].cpu().numpy() if len(output_prob.shape) == 4 else output_prob.cpu().numpy()
        outputs.append(output_prob)
    return outputs


# ---------------------------------------------------------------------------
# ONNX inference
# ---------------------------------------------------------------------------

def get_onnx_input_size(ort_session):
    """
    Read (H, W) from the ONNX model's input shape.
    Returns (H, W) as ints. Falls back to (512, 512) if dimensions are dynamic.
    """
    shape = ort_session.get_inputs()[0].shape  # e.g. [1, 3, H, W]
    h, w = shape[2], shape[3]
    if not (isinstance(h, int) and isinstance(w, int)):
        print("[WARN] Dynamic ONNX dimensions, falling back to 512x512.")
        return (512, 512)
    return (h, w)


def run_inference_onnx(image_np, ort_session, resize_size, threshold, boundaries=None):
    """
    Run ONNX inference on a single numpy image.
    resize_size: (H, W)
    Returns probability map array shape (H_model, W_model).
    Sigmoid is already included in the exported model.
    """
    transform = input_transform(resize_size)
    tensor = transform(image_np).unsqueeze(0).numpy()  # [1, 3, H, W]
    if boundaries is not None:
        boundaries.append(synchronized_time())
    ort_outputs = ort_session.run(None, {"input": tensor})
    if boundaries is not None:
        boundaries.append(synchronized_time())
    pred_prob = ort_outputs[0][0, 0].astype(np.float32)  # [H, W]
    return pred_prob


# ---------------------------------------------------------------------------
# OpenVINO inference (IR converted from the same ONNX -> identical contract)
# ---------------------------------------------------------------------------

def get_openvino_input_size(compiled):
    """Read (H, W) from the compiled OpenVINO model's input (dynamic -> 512x512)."""
    ps = compiled.input(0).get_partial_shape()  # [N, 3, H, W]
    try:
        return (ps[2].get_length(), ps[3].get_length())
    except Exception:  # noqa: BLE001 — dynamic spatial dims
        print("[WARN] Dynamic OpenVINO dimensions, falling back to 512x512.")
        return (512, 512)


def run_inference_openvino(image_np, compiled, resize_size, threshold, boundaries=None):
    """Run OpenVINO inference on a single image; returns a (H, W) probability map."""
    transform = input_transform(resize_size)
    tensor = transform(image_np).unsqueeze(0).numpy()  # [1, 3, H, W]
    if boundaries is not None:
        boundaries.append(synchronized_time())
    out = compiled(tensor)[compiled.output(0)]
    if boundaries is not None:
        boundaries.append(synchronized_time())
    return np.asarray(out)[0, 0].astype(np.float32)  # [H, W], sigmoid baked in


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def create_debug_overlay(image_np, mask_np, alpha=0.45):
    """Blend original image with a red overlay where mask == 1."""
    overlay = image_np.astype(np.float32)
    red = np.zeros_like(overlay)
    red[..., 0] = 255
    mask_3ch = np.stack([mask_np, mask_np, mask_np], axis=-1)
    blended = np.where(mask_3ch > 0, overlay * (1 - alpha) + red * alpha, overlay)
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))


def predict_folder(images_path, output_path, resize_size, threshold,
                   pytorch_model=None, ort_session=None, ov_compiled=None, batch_size=1,
                    model_file=None, load_ms=None, device=None):
    """
    Run inference on all images in images_path.
    Exactly one of pytorch_model / ort_session must be provided.
    Saves results to:
      output_path/images/ -- original images (unchanged)
      output_path/mask/   -- binary masks at original dimensions
      output_path/debug/  -- original with red mask overlay
    resize_size: (H, W) used for model inference.
    """
    out_mask   = os.path.join(output_path, "mask")
    out_debug  = os.path.join(output_path, "debug")
    os.makedirs(out_mask,   exist_ok=True)
    os.makedirs(out_debug,  exist_ok=True)

    def _collect(folder):
        found = []
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"):
            found.extend(glob.glob(os.path.join(folder, ext)))
        return sorted(set(found))

    # Accept both a flat folder of images and the paired-folder layout
    # (<images_path>/images/), which is what the CLI copies in when it seeds the
    # test folder from a validation split.
    image_files = _collect(images_path)
    if not image_files and os.path.isdir(os.path.join(images_path, "images")):
        images_path = os.path.join(images_path, "images")
        image_files = _collect(images_path)

    print(f"[INFO] Found {len(image_files)} images in {images_path}")

    if pytorch_model is not None:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    engine = "PyTorch" if pytorch_model is not None else "ONNX" if ort_session is not None else "OpenVINO"
    timings = InferenceTimings()
    for image_path in image_files:
        try:
            image = Image.open(image_path).convert("RGB")
            orig_w, orig_h = image.size
            start = synchronized_time(device)
            image_np = np.array(image)
            boundaries = []

            # --- inference ---
            if pytorch_model is not None:
                outputs = run_inference_pytorch([image_np], batch_size, pytorch_model, resize_size,
                                                threshold, boundaries, device=device)
                prob_np = outputs[0][0]  # (H_model, W_model)
            elif ort_session is not None:
                prob_np = run_inference_onnx(image_np, ort_session, resize_size, threshold, boundaries)
            else:
                prob_np = run_inference_openvino(image_np, ov_compiled, resize_size, threshold, boundaries)

            # Resize the continuous probability map, then threshold at original resolution.
            prob_pil = Image.fromarray((prob_np * 255).astype(np.uint8))
            prob_pil = prob_pil.resize((orig_w, orig_h), Image.BILINEAR)
            prob_np_orig = np.array(prob_pil).astype(np.float32) / 255.0
            mask_np_orig = (prob_np_orig > threshold).astype(np.float32)
            mask_pil = Image.fromarray((mask_np_orig * 255).astype(np.uint8))

            base_name = os.path.splitext(os.path.basename(image_path))[0] + ".png"

            overlay = create_debug_overlay(image_np, mask_np_orig)
            timings.add_boundaries(start, *boundaries, synchronized_time(device))
            mask_pil.save(os.path.join(out_mask, base_name))
            overlay.save(os.path.join(out_debug, base_name))

            print(f"[INFO] Processed: {os.path.basename(image_path)}")
        except Exception as e:
            print(f"[ERROR] Could not process {image_path}: {e}")

    active_device = device
    if ort_session is not None:
        active_device = ort_session.get_providers()[0]
    elif ov_compiled is not None:
        active_device = ov_compiled.get_property("EXECUTION_DEVICES")
    timings.save(output_path, model_file, engine, active_device, load_ms)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Segmentation prediction script.")
    parser.add_argument('commessa',     type=str, help='Commessa ID')
    parser.add_argument('modello',      type=str, help='Modello name')
    parser.add_argument('images_path',  type=str, help='Path to the directory of test images.')
    parser.add_argument('outputs_path', type=str, help='Path to the directory for output.')
    parser.add_argument('model_dir',    type=str, help='Path to the directory containing model checkpoints.')
    parser.add_argument('--threshold',  type=float, default=0.5, help='Mask threshold (0-1).')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto',
                        help='Inference device (default: automatic).')
    parser.add_argument(
        '--input-size',
        type=int,
        nargs=2,
        metavar=('HEIGHT', 'WIDTH'),
        help='Override inference input size, e.g. --input-size 1024 1024. Only used for PyTorch inference.',
    )
    parser.add_argument('--mode', choices=['pytorch', 'onnx'], default=None,
                        help='Inference engine; skips the interactive prompt.')
    parser.add_argument('--model-path', default=None,
                        help='Checkpoint (.ckpt) or model (.onnx) to use; skips the interactive selection.')
    args = parser.parse_args()

    # --- Load Config ---
    config_path = str(project_config_path(args.commessa, args.modello))
    try:
        with open(config_path) as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"[ERROR] Configuration file not found: {config_path}")
        sys.exit(1)

    model_cfg   = config.get("model", {})
    resize_size = tuple(model_cfg.get('input_size', (512, 512)))  # default da config
    resize_source = "config"
    if args.input_size is not None:
        resize_size = tuple(args.input_size)
        resize_source = "CLI override"

    # --- Inference engine: CLI flag, model extension, or interactive prompt ---
    if args.mode is not None:
        engine = "onnx" if args.mode == "onnx" else "pytorch"
    elif args.model_path is not None:
        # The engine is implied by the provided model file's extension.
        lp = args.model_path.lower()
        engine = "onnx" if lp.endswith(".onnx") else "openvino" if lp.endswith(".xml") else "pytorch"
    elif not sys.stdin.isatty():
        # Scripted/CI run (`vision test <project> <model>` with no flags): there is
        # nobody to answer the prompt, and asking anyway used to abort the run with
        # an EOFError. Default to the checkpoint engine.
        engine = "pytorch"
        print("[INFO] Non-interactive run: using the PyTorch (.ckpt) engine "
              "(pass --mode or --model-path to choose another).")
    else:
        print("=" * 47)
        print("Choose the inference mode:")
        print("  [1] PyTorch  (.ckpt)")
        print("  [2] ONNX     (.onnx)")
        print("  [3] OpenVINO (.xml)")
        print("=" * 47)
        mode_str = None
        while True:
            try:
                mode_str = input("Enter the number (1-3): ").strip()
            except EOFError:
                # No console attached after all (piped/scripted run): don't abort
                # the inference, fall back to the checkpoint engine.
                print("\n[INFO] No input available: using the PyTorch (.ckpt) engine "
                      "(pass --mode or --model-path to choose another).")
                mode_str = "1"
            if mode_str in ("1", "2", "3"):
                break
            print("Invalid choice.")
        engine = {"1": "pytorch", "2": "onnx", "3": "openvino"}[mode_str]

    from shared_utils import select_model_interactively

    if args.model_path is not None and not os.path.exists(args.model_path):
        print(f"[ERROR] Model not found: {args.model_path}")
        sys.exit(1)

    pytorch_model = None
    ort_session   = None
    ov_compiled   = None

    started = synchronized_time()
    if engine == "openvino":
        try:
            xml_path = args.model_path
            if not xml_path:
                ov_root = os.path.join(os.path.dirname(args.model_dir), "openvino_models")
                found = sorted(glob.glob(os.path.join(ov_root, "**", "*.xml"), recursive=True))
                if not found:
                    print(f"[ERROR] No OpenVINO IR (.xml) found in {ov_root}.")
                    sys.exit(1)
                xml_path = found[-1]
            import openvino as ov
            core = ov.Core()
            if args.device == 'cuda' and 'GPU' not in core.available_devices:
                raise RuntimeError('OpenVINO GPU is unavailable.')
            device = ('CPU' if args.device == 'cpu' else
                      'GPU' if 'GPU' in core.available_devices else 'CPU')
            ov_compiled = core.compile_model(core.read_model(xml_path), device)
            resize_size = get_openvino_input_size(ov_compiled)
            print(f"[INFO] OpenVINO inference on {device} | {xml_path}")
            print(f"[INFO] Inference size from the model: {resize_size[1]}x{resize_size[0]} (WxH)")
        except Exception as e:
            print(f"[ERROR] Could not load the OpenVINO model: {e}")
            sys.exit(1)
    elif engine == "onnx":
        onnx_dir = os.path.join(os.path.dirname(args.model_dir), "onnx_models")
        print("-" * 60)
        print(f"[INFO] Modelli ONNX disponibili in: {onnx_dir}")
        print("-" * 60)
        try:
            onnx_path = args.model_path or select_model_interactively(onnx_dir, '.onnx')
            if not onnx_path:
                sys.exit(0)
            import onnxruntime
            # Request the CUDA provider only if it is actually available: asking
            # for a missing provider makes onnxruntime fall back to CPU SILENTLY.
            # We surface the real device instead (and warn on CPU fallback).
            available = onnxruntime.get_available_providers()
            if args.device == 'cuda' and 'CUDAExecutionProvider' not in available:
                raise RuntimeError('CUDAExecutionProvider is unavailable for segmentation ONNX.')
            providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                         if args.device != 'cpu' and 'CUDAExecutionProvider' in available
                         else ["CPUExecutionProvider"])
            ort_session = onnxruntime.InferenceSession(onnx_path, providers=providers)
            active = ort_session.get_providers()[0]
            if active == "CUDAExecutionProvider":
                print("[INFO] ONNX inference on GPU (CUDAExecutionProvider).")
            else:
                print("[WARN] ONNX inference on CPU: 'CUDAExecutionProvider' not available "
                      "in this environment ('onnxruntime' installed, not 'onnxruntime-gpu').")
            resize_size = get_onnx_input_size(ort_session)
            print(f"[INFO] Inference size read from the ONNX model: {resize_size[1]}x{resize_size[0]} (WxH)")
        except Exception as e:
            print(f"[ERROR] Could not load the ONNX model: {e}")
            sys.exit(1)
    else:
        print("-" * 60)
        print(f"[INFO] Checkpoint disponibili in: {args.model_dir}")
        print("-" * 60)
        try:
            ckpt_path = args.model_path or select_model_interactively(args.model_dir, '.ckpt')
            if not ckpt_path:
                sys.exit(0)
            pytorch_model = SegmentationModels.load_from_checkpoint(
                ckpt_path,
                arch=model_cfg.get("architecture", "fpn"),
                encoder_name=model_cfg.get("backbone", "resnet34"),
                in_channels=model_cfg.get("in_channels", 3),
                out_classes=model_cfg.get("out_classes", 1),
            )
            selected_device = (args.device if args.device != 'auto' else
                               'cuda' if torch.cuda.is_available() else 'cpu')
            if selected_device == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA is unavailable for PyTorch segmentation.')
            pytorch_model.eval().to(selected_device)
            print(f"[INFO] PyTorch inference on {'GPU' if selected_device == 'cuda' else 'CPU'} "
                  f"({selected_device}).")
            print(f"[INFO] Inference size from {resize_source}: {resize_size[1]}x{resize_size[0]} (WxH)")
        except Exception as e:
            print(f"[ERROR] Could not load the model: {e}")
            sys.exit(1)

    # --- Run Prediction ---
    print(f"[INFO] Running prediction on: {args.images_path}")
    predict_folder(
        images_path=args.images_path,
        output_path=args.outputs_path,
        resize_size=resize_size,
        threshold=args.threshold,
        pytorch_model=pytorch_model,
        ort_session=ort_session,
        ov_compiled=ov_compiled,
        model_file=xml_path if engine == "openvino" else onnx_path if engine == "onnx" else ckpt_path,
        load_ms=(synchronized_time(selected_device if engine == 'pytorch' else None)
                 - started) * 1000,
        device=selected_device if engine == 'pytorch' else None,
    )
    print("[INFO] Prediction complete.")
    print("[INFO] Output saved to:")
    print(f"       images/ -> {os.path.join(args.outputs_path, 'images')}")
    print(f"       mask/   -> {os.path.join(args.outputs_path, 'mask')}")
    print(f"       debug/  -> {os.path.join(args.outputs_path, 'debug')}")
