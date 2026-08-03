"""Serve a trained YOLO detection model over HTTP (FastAPI).

Reuses ``test.py`` helpers (config/imgsz reading and the OpenVINO IR wrapper) so
the served predictions match ``test``. Ultralytics loads ``.pt`` and ``.onnx``
natively; a plain OpenVINO ``.xml`` is wrapped into the ``*_openvino_model``
layout first.

Usage::

    python serve.py <commessa> <modello> <model_file> [--host H] [--port P]
"""

import argparse
import os
import sys

scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from test import _imgsz_from_config, _openvino_model_dir, _read_config

import serve_utils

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
        return {"detections": detections, "count": len(detections)}

    task_label = "instance_segmentation" if is_seg else "detection"
    title_kind = "YOLO-seg" if is_seg else "YOLO"
    meta = {"title": f"object detection ({title_kind}) — {commessa}/{modello}",
            "task": task_label, "backend": "object_detection",
            "engine": engine_label, "device": str(device)}
    return predict, meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve a YOLO detection model over HTTP.")
    parser.add_argument("commessa")
    parser.add_argument("modello")
    parser.add_argument("model_file", help="Checkpoint (.pt) / ONNX (.onnx) / OpenVINO (.xml).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    import torch
    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu")
    predict, meta = build_predictor(args.commessa, args.modello, args.model_file, device)
    serve_utils.serve(predict, meta=meta, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
