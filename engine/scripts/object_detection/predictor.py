"""YOLO detection/segmentation predictor — ``predict(image, conf) -> dict``.

Reuses ``test.py`` helpers (config/imgsz reading and the OpenVINO IR wrapper) so
predictions match ``test``. Ultralytics loads ``.pt`` and ``.onnx`` natively; a
plain OpenVINO ``.xml`` is wrapped into the ``*_openvino_model`` layout first.
For ``-seg`` models each detection also carries its polygon. Consumed by the UI.
"""

import os
import sys

scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from test import _imgsz_from_config, _openvino_model_dir, _read_config

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
from ultralytics import YOLO  # noqa: E402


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
        result = model.predict(image, **kwargs)[0]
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

    title_kind = "YOLO-seg" if is_seg else "YOLO"
    meta = {"title": f"object detection ({title_kind}) — {commessa}/{modello}",
            "task": task_label, "backend": "object_detection",
            "engine": engine_label, "device": str(device)}
    return predict, meta
