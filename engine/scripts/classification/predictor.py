"""Classification predictor — builds a ``predict(image, conf) -> dict`` callable.

Reuses the exact loaders of ``test.py`` (PyTorch / ONNX / OpenVINO, picked from
the model file's extension) so predictions match ``test``. Class names come from
the project config (the ONNX/IR don't carry them). Consumed by the Streamlit UI.
"""

import os
import sys
from pathlib import Path

scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from test import load_model, load_onnx, load_openvino

import numpy as np
import torch
import yaml
from config_paths import PATHS


def _class_names(config: dict, num_classes: int) -> list:
    names = (config.get("model") or {}).get("class_names")
    if isinstance(names, list) and len(names) == num_classes:
        return [str(n) for n in names]
    return [str(i) for i in range(num_classes)]


def build_predictor(commessa: str, modello: str, model_file: str, device: str):
    cfg_path = Path(PATHS["data"]) / commessa / modello / "config.yaml"
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {} if cfg_path.exists() else {}

    lower = model_file.lower()
    session = compiled = ov_out = model = input_name = None
    if lower.endswith(".onnx"):
        engine = "onnx"
        session, input_name, input_shape, num_classes = load_onnx(model_file)
        engine_label = f"ONNX ({'/'.join(session.get_providers())})"
    elif lower.endswith(".xml"):
        engine = "openvino"
        compiled, ov_out, input_shape, num_classes = load_openvino(model_file)
        engine_label = "OpenVINO"
    else:
        engine = "pytorch"
        torch_device = torch.device(device)
        model, input_shape, num_classes = load_model(model_file, torch_device)
        engine_label = f"PyTorch ({'GPU' if torch_device.type == 'cuda' else 'CPU'})"

    class_names = _class_names(config, num_classes)
    h, w = int(input_shape[0]), int(input_shape[1])
    default_thr = float((config.get("test") or {}).get("threshold", 0.5))

    def predict(image, conf):
        threshold = default_thr if conf is None else float(conf)
        # RGB [0,1], resized to the model size (matches training's ToTensor on RGB).
        arr = np.asarray(image.resize((w, h))).astype("float32") / 255.0
        chw = np.transpose(arr, (2, 0, 1))[None]
        if engine == "onnx":
            logits = torch.from_numpy(session.run(None, {input_name: chw})[0])
        elif engine == "openvino":
            logits = torch.from_numpy(np.asarray(compiled(chw)[ov_out]))
        else:
            with torch.no_grad():
                logits = model(torch.from_numpy(chw).to(next(model.parameters()).device))
        with torch.no_grad():
            if num_classes == 2:
                score = float(torch.sigmoid(logits)[0, 0])
                idx = 1 if score >= threshold else 0
                probs = {class_names[0]: 1.0 - score, class_names[1]: score}
            else:
                p = torch.softmax(logits, dim=1)[0]
                idx = int(p.argmax())
                score = float(p[idx])
                probs = {class_names[i]: float(p[i]) for i in range(num_classes)}
        return {"task": "classification", "class": idx, "class_name": class_names[idx],
                "score": score, "probabilities": probs}

    meta = {"title": f"classification — {commessa}/{modello}", "task": "classification",
            "backend": "classification", "engine": engine_label,
            "device": device, "classes": class_names}
    return predict, meta
