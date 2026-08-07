"""YOLO detection/segmentation predictor — ``predict(image, conf) -> dict``.

Two builders, both returning ``(predict, meta)`` for the Streamlit UI:
* ``build_predictor`` — a trained project model (``.pt`` / ``.onnx`` / OpenVINO
  ``.xml``), reusing ``test.py`` helpers so predictions match ``test``.
* ``build_demo_predictor`` — a COCO-pretrained model (no project/training), for
  the UI's "try it" demo mode.
For ``-seg`` models each detection also carries its polygon.
"""

import os
import sys

scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from test import _imgsz_from_config, _openvino_model_dir, _read_config

import pretrained_cache

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
from ultralytics import YOLO  # noqa: E402


def _result_to_dict(result, task_label: str) -> dict:
    """Convert an Ultralytics result to the UI's detection dict (boxes + polygons)."""
    names = result.names
    # For -seg models Ultralytics also returns per-instance polygons (pixels),
    # aligned by index with the boxes.
    polygons = result.masks.xy if getattr(result, "masks", None) is not None else None
    detections = []
    if result.boxes is not None:
        for i, box in enumerate(result.boxes):
            cls = int(box.cls[0])
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            det = {
                "class": cls,
                "class_name": names.get(cls, str(cls)),
                "confidence": float(box.conf[0]),
                "bbox_xyxy": [x1, y1, x2, y2],
            }
            if polygons is not None and i < len(polygons):
                det["polygon"] = [[float(x), float(y)] for x, y in polygons[i]]
            detections.append(det)
    return {"task": task_label, "detections": detections, "count": len(detections)}


def build_predictor(commessa: str, modello: str, model_file: str, device):
    cfg = _read_config(commessa, modello)
    is_seg = "seg" in str(cfg.get("model", "")).lower()
    lower = model_file.lower()
    weights = model_file
    if lower.endswith(".xml"):
        task = "segment" if is_seg else "detect"
        weights = _openvino_model_dir(
            model_file, _imgsz_from_config(commessa, modello), cfg.get("names", {}), task)
        engine_label = "OpenVINO"
    elif lower.endswith(".onnx"):
        engine_label = "ONNX"
    else:
        engine_label = "PyTorch"

    model = YOLO(weights)
    imgsz = _imgsz_from_config(commessa, modello)
    task_label = "instance_segmentation" if is_seg else "detection"

    def predict(image, conf):
        kwargs = {"verbose": False, "device": device}
        if conf is not None:
            kwargs["conf"] = float(conf)
        if imgsz is not None:
            kwargs["imgsz"] = imgsz
        return _result_to_dict(model.predict(image, **kwargs)[0], task_label)

    title_kind = "YOLO-seg" if is_seg else "YOLO"
    meta = {"title": f"object detection ({title_kind}) — {commessa}/{modello}",
            "task": task_label, "backend": "object_detection",
            "engine": engine_label, "device": str(device)}
    return predict, meta


def build_demo_predictor(variant: str, task: str, device):
    """COCO-pretrained YOLO (no project) for the UI demo mode; weights auto-download."""
    variant = variant or "yolo11n"
    v = variant
    if task == "segmentation" and "-seg" not in v:
        v = f"{v}-seg"
    model_name = v if v.endswith(".pt") else f"{v}.pt"
    task_label = "instance_segmentation" if task == "segmentation" else "detection"
    # Load inside the shared cache so COCO weights land there (not the repo root).
    with pretrained_cache.cache_cwd():
        model = YOLO(model_name)

    def predict(image, conf):
        kwargs = {"verbose": False, "device": device}
        if conf is not None:
            kwargs["conf"] = float(conf)
        return _result_to_dict(model.predict(image, **kwargs)[0], task_label)

    meta = {"title": f"DEMO — YOLO {variant} (COCO-pretrained)", "task": task_label,
            "backend": "object_detection", "engine": "PyTorch (COCO)", "device": str(device)}
    return predict, meta
