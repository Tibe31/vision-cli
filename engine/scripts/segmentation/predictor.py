"""Semantic-segmentation predictor — ``predict(image, conf) -> dict``.

Reuses ``test.py``'s inference (PyTorch / ONNX / OpenVINO, picked from the model
file's extension) so the mask matches ``test``. ``predict`` returns the binary
foreground mask as a base64 PNG at the original resolution + coverage stats.
Consumed by the Streamlit UI.
"""

import base64
import io
import os
import sys
from pathlib import Path

scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if scripts_dir not in sys.path:
    sys.path.insert(0, scripts_dir)

from test import (
    SegmentationModels,
    get_onnx_input_size,
    get_openvino_input_size,
    run_inference_onnx,
    run_inference_openvino,
    run_inference_pytorch,
)

import numpy as np
import yaml
from config_paths import PATHS
from PIL import Image


def _mask_to_png_b64(mask: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(mask).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_predictor(commessa: str, modello: str, model_file: str, device: str):
    cfg_path = Path(PATHS["data"]) / commessa / modello / "config.yaml"
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {} if cfg_path.exists() else {}
    model_cfg = config.get("model", {}) or {}

    lower = model_file.lower()
    if lower.endswith(".onnx"):
        import onnxruntime
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if "CUDAExecutionProvider" in onnxruntime.get_available_providers()
                     else ["CPUExecutionProvider"])
        session = onnxruntime.InferenceSession(model_file, providers=providers)
        resize_size = get_onnx_input_size(session)
        engine_label = f"ONNX ({session.get_providers()[0]})"

        def infer(image_np, thr):
            return run_inference_onnx(image_np, session, resize_size, thr)
    elif lower.endswith(".xml"):
        import openvino as ov
        core = ov.Core()
        ov_device = "GPU" if "GPU" in core.available_devices else "CPU"
        compiled = core.compile_model(core.read_model(model_file), ov_device)
        resize_size = get_openvino_input_size(compiled)
        engine_label = f"OpenVINO ({ov_device})"

        def infer(image_np, thr):
            return run_inference_openvino(image_np, compiled, resize_size, thr)
    else:
        import torch
        model = SegmentationModels.load_from_checkpoint(
            model_file,
            arch=model_cfg.get("architecture", "fpn"),
            encoder_name=model_cfg.get("backbone", "resnet34"),
            in_channels=model_cfg.get("in_channels", 3),
            out_classes=model_cfg.get("out_classes", 1),
        )
        model.eval()
        resize_size = tuple(model_cfg.get("input_size", (512, 512)))
        engine_label = f"PyTorch ({'GPU' if torch.cuda.is_available() else 'CPU'})"

        def infer(image_np, thr):
            return run_inference_pytorch([image_np], 1, model, resize_size, thr)[0][0]

    def predict(image, conf):
        threshold = 0.5 if conf is None else float(conf)
        orig_w, orig_h = image.size
        prob = infer(np.array(image), threshold)  # (H_model, W_model), sigmoid baked in
        # Resize the continuous probability map to original size, then threshold.
        prob_pil = Image.fromarray((prob * 255).astype("uint8")).resize((orig_w, orig_h), Image.BILINEAR)
        prob_orig = np.asarray(prob_pil).astype("float32") / 255.0
        mask = ((prob_orig > threshold).astype("uint8")) * 255
        positive = int((mask > 0).sum())
        return {
            "task": "segmentation",
            "width": orig_w,
            "height": orig_h,
            "threshold": threshold,
            "positive_pixels": positive,
            "positive_ratio": positive / float(orig_w * orig_h),
            "mask_png_base64": _mask_to_png_b64(mask),
        }

    meta = {"title": f"segmentation — {commessa}/{modello}", "task": "segmentation",
            "backend": "segmentation", "engine": engine_label, "device": device}
    return predict, meta
