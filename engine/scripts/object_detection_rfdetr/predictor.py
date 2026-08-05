"""RF-DETR detection/segmentation predictor — ``predict(image, conf) -> dict``.

Reuses ``test.py``'s inference wrappers (``_OnnxRFDETR`` / ``_OpenvinoRFDETR``
for the exported formats, ``RFDETR.from_checkpoint`` for the ``.pth``) and the
same COCO->YOLO class remap, so predictions match ``test``. For segmentation
each detection also carries its polygon (from the mask); ONNX/OpenVINO stay
detection-only (masks aren't exported). Consumed by the Streamlit UI.
"""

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

from object_detection_rfdetr.yolo_coco import is_segmentation


def _mask_to_polygon(mask):
    """Largest external contour of a boolean mask as a list of [x, y] pixel points."""
    import cv2

    contours, _ = cv2.findContours(
        (mask.astype("uint8") * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    poly = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(poly) < 3:
        return None
    return [[float(x), float(y)] for x, y in poly]


def build_predictor(commessa: str, modello: str, model_file: str, device: str):
    config = _read_config(commessa, modello)
    names = config.get("names", {}) or {}
    seg = is_segmentation(config.get("model", ""))

    lower = model_file.lower()
    if lower.endswith((".onnx", ".xml")):
        # The exported RF-DETR formats produce boxes only — masks aren't exported.
        if seg:
            raise SystemExit("[UI] RF-DETR segmentation non è servibile da ONNX/OpenVINO "
                             "(le maschere non sono esportate). Usa il checkpoint .pth.")
        if lower.endswith(".onnx"):
            engine, model = "ONNX", _OnnxRFDETR(model_file, device=device)
        else:
            engine, model = "OpenVINO", _OpenvinoRFDETR(model_file, device=device)
    else:
        from rfdetr import RFDETR
        engine, model = "PyTorch", RFDETR.from_checkpoint(model_file, device=device)

    task_label = "instance_segmentation" if seg else "detection"

    def predict(image, conf):
        threshold = 0.5 if conf is None else float(conf)
        dets = model.predict(image, threshold=threshold)
        class_ids = dets.class_id if dets.class_id is not None else []
        confs = dets.confidence if dets.confidence is not None else []
        masks = dets.mask if (seg and dets.mask is not None) else None
        detections = []
        for i, ((x1, y1, x2, y2), cls, cf) in enumerate(zip(dets.xyxy, class_ids, confs)):
            yolo_cls = _to_yolo_class(cls)
            det = {
                "class": yolo_cls,
                "class_name": str(_class_name(names, yolo_cls)),
                "confidence": float(cf),
                "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
            }
            if masks is not None and i < len(masks):
                poly = _mask_to_polygon(masks[i])
                if poly is not None:
                    det["polygon"] = poly
            detections.append(det)
        return {"task": task_label, "detections": detections, "count": len(detections)}

    kind = "RF-DETR-seg" if seg else "RF-DETR"
    meta = {"title": f"object detection ({kind}) — {commessa}/{modello}",
            "task": task_label, "backend": "object_detection_rfdetr",
            "engine": engine, "device": str(device)}
    return predict, meta
