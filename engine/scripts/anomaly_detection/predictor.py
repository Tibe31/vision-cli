"""Anomaly-detection predictor — ``predict(image, conf) -> dict``.

Runs the ONNX exported by training (``onnx_models/<modello>.onnx``) with its
sibling ``metadata.json`` (produced by anomalib's export: the albumentations
transform + normalization thresholds), reproducing anomalib's post-processing
for a single image. Returns the (normalized) anomaly score, the anomalous/normal
label and — for segmentation models — a JET heat-map as a base64 PNG at the
original resolution. Consumed by the Streamlit UI.

NOTE: this reuses what training exports (ONNX + metadata.json); it needs the
model to have been exported (``optimization.export_mode: onnx``).
"""

import base64
import io
import json
import os
import sys
from pathlib import Path

scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

import numpy as np
from inference_timing import synchronized_time
from PIL import Image


def _normalize_min_max(x, threshold, mn, mx):
    """anomalib's min-max normalization: centre the threshold at 0.5, clip to [0,1]."""
    denom = (mx - mn) if (mx - mn) != 0 else 1.0
    return np.clip(((x - threshold) / denom) + 0.5, 0.0, 1.0)


def build_predictor(commessa: str, modello: str, model_file: str, device: str):
    onnx_path = Path(model_file)
    meta_path = onnx_path.with_suffix(".json")
    if not meta_path.exists():
        raise SystemExit(
            f"[UI] metadata.json non trovato accanto all'ONNX anomaly ({meta_path}). "
            "Ri-allena/esporta il modello con 'optimization.export_mode: onnx' nel config.")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    import albumentations as A
    import onnxruntime as ort

    transform = A.from_dict(metadata["transform"])
    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                 if (str(device) != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers())
                 else ["CPUExecutionProvider"])
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    input_name = session.get_inputs()[0].name

    image_threshold = float(metadata.get("image_threshold", 0.5))
    pixel_threshold = float(metadata.get("pixel_threshold", image_threshold))
    mn = float(metadata.get("min", 0.0))
    mx = float(metadata.get("max", 1.0))
    engine_label = f"ONNX ({session.get_providers()[0]})"

    def predict(image, conf, boundaries=None):
        img_np = np.array(image)  # RGB HWC
        orig_h, orig_w = img_np.shape[:2]
        processed = np.asarray(transform(image=img_np)["image"], dtype="float32")
        if processed.ndim == 3:
            processed = processed[None]  # add batch dim -> NCHW

        if boundaries is not None:
            boundaries.append(synchronized_time())
        predictions = np.asarray(session.run(None, {input_name: processed})[0])
        if boundaries is not None:
            boundaries.append(synchronized_time())
        if predictions.ndim <= 1 or predictions.size == 1:
            pred_score = float(predictions.reshape(-1)[0])  # classification model
            anomaly_map = None
        else:
            anomaly_map = predictions.squeeze()             # segmentation model
            pred_score = float(anomaly_map.reshape(-1).max())

        is_anomaly = bool(pred_score >= (image_threshold if conf is None else conf))
        norm_score = float(_normalize_min_max(np.array(pred_score), image_threshold, mn, mx))
        result = {"task": "anomaly", "pred_score": norm_score, "is_anomaly": is_anomaly}

        if anomaly_map is not None:
            import cv2
            norm_map = _normalize_min_max(anomaly_map, pixel_threshold, mn, mx)
            heat = cv2.resize((norm_map * 255).astype("uint8"), (orig_w, orig_h))
            color = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
            buf = io.BytesIO()
            Image.fromarray(color).save(buf, format="PNG")
            result["heatmap_png_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")

        return result

    meta = {"title": f"anomaly detection — {commessa}/{modello}", "task": "anomaly",
            "backend": "anomaly_detection", "engine": engine_label, "device": session.get_providers()[0]}
    return predict, meta
