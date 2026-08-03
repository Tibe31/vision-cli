"""Serve a trained RF-DETR detection model over HTTP (FastAPI).

Reuses ``test.py``'s inference wrappers (``_OnnxRFDETR`` / ``_OpenvinoRFDETR``
for the exported formats, ``RFDETR.from_checkpoint`` for the ``.pth``) and the
same COCO->YOLO class remap, so the served predictions match ``test``. RF-DETR
*segmentation* is not served yet (detection only).

Usage::

    python serve.py <commessa> <modello> <model_file> [--host H] [--port P]
"""

import argparse
import os
import sys

# RF-DETR prints Unicode tables; force UTF-8 on Windows so cp1252 doesn't crash.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from test import _class_name, _OnnxRFDETR, _OpenvinoRFDETR, _read_config, _to_yolo_class

import serve_utils

from object_detection_rfdetr.yolo_coco import is_segmentation


def build_predictor(commessa: str, modello: str, model_file: str, device: str):
    config = _read_config(commessa, modello)
    names = config.get("names", {}) or {}
    if is_segmentation(config.get("model", "")):
        raise SystemExit("[serve] RF-DETR segmentation non è ancora servibile (solo detection). "
                         "Usa il checkpoint con 'test'.")

    lower = model_file.lower()
    if lower.endswith(".onnx"):
        engine, model = "ONNX", _OnnxRFDETR(model_file, device=device)
    elif lower.endswith(".xml"):
        engine, model = "OpenVINO", _OpenvinoRFDETR(model_file, device=device)
    else:
        from rfdetr import RFDETR
        engine, model = "PyTorch", RFDETR.from_checkpoint(model_file, device=device)

    def predict(image, conf):
        threshold = 0.5 if conf is None else float(conf)
        dets = model.predict(image, threshold=threshold)
        class_ids = dets.class_id if dets.class_id is not None else []
        confs = dets.confidence if dets.confidence is not None else []
        detections = []
        for (x1, y1, x2, y2), cls, cf in zip(dets.xyxy, class_ids, confs):
            yolo_cls = _to_yolo_class(cls)
            detections.append({
                "class": yolo_cls,
                "class_name": str(_class_name(names, yolo_cls)),
                "confidence": float(cf),
                "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
            })
        return {"detections": detections, "count": len(detections)}

    meta = {"title": f"object detection (RF-DETR) — {commessa}/{modello}",
            "task": "detection", "backend": "object_detection_rfdetr",
            "engine": engine, "device": str(device)}
    return predict, meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve an RF-DETR detection model over HTTP.")
    parser.add_argument("commessa")
    parser.add_argument("modello")
    parser.add_argument("model_file", help="Checkpoint (.pth) / ONNX (.onnx) / OpenVINO (.xml).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    def _cuda():
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:  # noqa: BLE001
            return False

    device = args.device or ("cuda" if _cuda() else "cpu")
    predict, meta = build_predictor(args.commessa, args.modello, args.model_file, device)
    serve_utils.serve(predict, meta=meta, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
