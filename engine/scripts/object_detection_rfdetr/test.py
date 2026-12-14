"""RF-DETR object-detection inference entry point (Roboflow ``rfdetr``).

Thin wrapper around ``RFDETR.predict``. Interactively selects a trained
``.pth`` checkpoint, runs inference on a folder of images, and saves annotated
images plus YOLO-format ``.txt`` labels to the output directory — matching the
contract of the Ultralytics test wrapper so the two backends are interchangeable
downstream.

Usage::

    python test.py <commessa> <modello> <images_path> <outputs_path> <model_dir> [--conf-thres 0.5]
"""

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import yaml

# RF-DETR prints Unicode tables; force UTF-8 on the console streams so the
# default Windows codepage (cp1252) does not crash with UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# Ensure the shared scripts/ directory is importable (config_paths, shared_utils).
scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import project_config_path
from inference_timing import InferenceTimings, synchronized_time

from object_detection_rfdetr.variants import COMPACT_ONNX_SUFFIX
from object_detection_rfdetr.yolo_coco import is_segmentation

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff"}


def _select_checkpoint(model_dir: str):
    """Resolve a trained RF-DETR ``.pth`` checkpoint under ``model_dir``.

    RF-DETR writes checkpoints inside ``models/<run>/`` (not the ``models/`` root
    the CLI passes), so the search is recursive. ``checkpoint_best_total.pth`` (the
    consolidated best of regular vs EMA) is preferred; when several runs exist the
    user is asked to choose, mirroring ``shared_utils.select_model_interactively``.
    """
    root = Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Model directory not found at: {model_dir}")

    candidates = sorted(root.rglob("checkpoint_best_total.pth")) or sorted(root.rglob("*.pth"))
    if not candidates:
        raise FileNotFoundError(f"No '.pth' checkpoint found under: {model_dir}")
    if len(candidates) == 1:
        print(f"Found single checkpoint, using: {candidates[0].name}")
        return str(candidates[0])

    separator = "=" * 47
    print(separator)
    print("Available checkpoints - pick one:")
    print(separator)
    for i, path in enumerate(candidates):
        print(f"  [{i + 1}] {path.parent.name}/{path.name}")
    print(separator)
    while True:
        try:
            choice = input(f"Enter the number (1-{len(candidates)}) or press Enter to cancel: ")
        except (KeyboardInterrupt, EOFError):
            print("\nSelection cancelled.")
            return None
        if not choice.strip():
            print("\nSelection cancelled.")
            return None
        try:
            idx = int(choice)
        except ValueError:
            print("Invalid input. Enter a number.")
            continue
        if 1 <= idx <= len(candidates):
            return str(candidates[idx - 1])
        print(f"Invalid number. Enter a number between 1 and {len(candidates)}.")


def get_parser() -> argparse.ArgumentParser:
    """Return the CLI argument parser."""
    parser = argparse.ArgumentParser(description="RF-DETR inference (Roboflow rfdetr).")
    parser.add_argument("commessa", help="Project number (e.g. 1230)")
    parser.add_argument("modello", help="Station/model name (e.g. st1)")
    parser.add_argument("images_path", help="Directory of test images.")
    parser.add_argument("outputs_path", help="Output directory for results.")
    parser.add_argument("model_dir", help="Directory containing the trained checkpoint(s).")
    parser.add_argument("--conf-thres", type=float, default=0.5, help="Confidence threshold (0-1).")
    parser.add_argument("--device", default=None, help="torch device, e.g. cuda, cuda:0 or cpu")
    parser.add_argument("--model-path", default=None,
                        help="Checkpoint (.pth) to use; skips the interactive selection.")
    return parser


def _gather_images(images_path) -> list:
    """Collect image files from ``images_path``.

    Accepts both a flat folder of images and the paired-folder layout
    (``<images_path>/images/``) the CLI produces when it copies a validation
    split into the test folder.
    """
    root = Path(images_path)
    if not root.is_dir():
        return []
    direct = sorted(
        p for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if direct:
        return direct
    sub = root / "images"
    if sub.is_dir():
        return sorted(
            p for p in sub.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    return []


def _read_config(commessa: str, modello: str) -> dict:
    """Read the project config.yaml (empty dict if missing/invalid)."""
    cfg_path = project_config_path(commessa, modello)
    if not cfg_path.exists():
        return {}
    try:
        with open(cfg_path) as f:
            return yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return {}


def _to_yolo_class(category_id) -> int:
    """Map an RF-DETR prediction ``class_id`` back to the original YOLO class.

    The COCO categories written by ``yolo_coco`` use ``category_id = yolo_class + 1``
    (1-based, COCO convention), and RF-DETR's ``predict`` returns those original
    category ids — so the inverse is ``category_id - 1``.
    """
    return max(0, int(category_id) - 1)


def _class_name(names, yolo_class: int):
    """Look up a class name from the ``names`` config (dict or list form).

    ``names`` may be a ``{id: name}`` dict (int or str keys) or a ``[name, ...]``
    list. Falls back to the integer class id when no name is available.
    """
    if isinstance(names, dict):
        if yolo_class in names:
            return names[yolo_class]
        return names.get(str(yolo_class), yolo_class)
    if isinstance(names, (list, tuple)) and 0 <= yolo_class < len(names):
        return names[yolo_class]
    return yolo_class


def _detections_to_yolo(detections, width: int, height: int) -> list[str]:
    """Convert supervision Detections (xyxy px) to normalised YOLO box label lines."""
    lines = []
    class_ids = detections.class_id if detections.class_id is not None else []
    for (x1, y1, x2, y2), cls in zip(detections.xyxy, class_ids):
        cx = ((x1 + x2) / 2) / width
        cy = ((y1 + y2) / 2) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        lines.append(f"{_to_yolo_class(cls)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def _detections_to_yolo_seg(detections, width: int, height: int) -> list[str]:
    """Convert instance masks to normalised YOLO-segmentation polygon label lines.

    Each mask becomes one line ``<class> x1 y1 x2 y2 ...`` (normalised polygon,
    largest external contour). Mirrors the YOLO-seg label format so the output
    is interchangeable with the Ultralytics segmentation wrapper.
    """
    import cv2

    lines = []
    masks = detections.mask if detections.mask is not None else []
    class_ids = detections.class_id if detections.class_id is not None else []
    for mask, cls in zip(masks, class_ids):
        contours, _ = cv2.findContours(
            (mask.astype("uint8") * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        polygon = max(contours, key=cv2.contourArea).reshape(-1, 2)
        if len(polygon) < 3:  # need at least a triangle
            continue
        coords = " ".join(f"{x/width:.6f} {y/height:.6f}" for x, y in polygon)
        lines.append(f"{_to_yolo_class(cls)} {coords}")
    return lines


def _rfdetr_preprocess(image, resolution):
    """Reproduce ``RFDETR.predict`` preprocessing; return (batch_np, orig_h, orig_w)."""
    import numpy as np
    from PIL import Image
    from rfdetr.export.inference import preprocess_to_nchw

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    image = image.convert("RGB")
    height, width = image.height, image.width
    batch = preprocess_to_nchw(
        image, height=resolution[0], width=resolution[1], channels=3
    )
    return batch, int(height), int(width)


def _rfdetr_detections(dets, logits, orig_h, orig_w, threshold, postprocess):
    """Feed exported ``dets``/``labels`` through PostProcess -> filtered sv.Detections."""
    import numpy as np
    import supervision as sv
    import torch

    predictions = {
        "pred_boxes": torch.from_numpy(np.asarray(dets)),
        "pred_logits": torch.from_numpy(np.asarray(logits)),
    }
    result = postprocess(predictions, target_sizes=torch.tensor([[orig_h, orig_w]]))[0]
    scores, labels, boxes = result["scores"], result["labels"], result["boxes"]
    keep = scores > threshold
    return sv.Detections(
        xyxy=boxes[keep].float().cpu().numpy(),
        confidence=scores[keep].float().cpu().numpy(),
        class_id=labels[keep].cpu().numpy(),
    )


def load_onnx_model(weights, device):
    if str(weights).lower().endswith(COMPACT_ONNX_SUFFIX):
        from rfdetr import RFDETRInference

        return RFDETRInference(weights, device="cpu")
    return _OnnxRFDETR(weights, device=device)


def _onnx_pretrained_names(weights):
    """Return embedded or sidecar class labels for exported pretrained models."""
    try:
        if str(weights).lower().endswith(".xml"):
            details = json.loads(Path(weights).with_suffix(".json").read_text(encoding="utf-8"))
            names = details.get("names")
            if isinstance(names, dict) and names:
                return {int(key): value for key, value in names.items()}, True
            return {}, False
        import onnx
        model = onnx.load(str(weights), load_external_data=False)
        metadata = {item.key: item.value for item in model.metadata_props}
        details = json.loads(metadata.get("rfdetr_inference", "{}"))
        names = details.get("class_id_to_name")
        if isinstance(names, dict) and names:
            return {int(key): value for key, value in names.items()}, True
    except Exception:  # noqa: BLE001
        pass
    return {}, False


class _OnnxRFDETR:
    """ONNX-Runtime stand-in for ``RFDETR`` with a matching ``predict`` (detection).

    Reproduces ``RFDETR.predict`` exactly for detection: same preprocessing, the
    exported ``dets``/``labels`` fed through RF-DETR's official ``PostProcess``,
    and the same ``scores > threshold`` filter — so the returned ``sv.Detections``
    match the checkpoint path and the rest of this script is unchanged.
    Segmentation masks are not produced.
    """

    def __init__(self, onnx_path: str, device: str = "cpu"):
        device = str(device)
        available = None
        if device == "auto":
            import onnxruntime as ort
            available = ort.get_available_providers()
            wants_cuda = "CUDAExecutionProvider" in available
        else:
            wants_cuda = device.startswith("cuda")
        if wants_cuda:
            # PyTorch's CUDA wheel provides the CUDA/cuDNN DLLs consumed by ORT.
            # Import it before session creation so Windows resolves those DLLs.
            import torch  # noqa: F401
        import onnxruntime as ort
        from rfdetr.models.postprocess import PostProcess

        available = available or ort.get_available_providers()
        if wants_cuda and "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                "CUDA was requested, but this ONNX Runtime installation has no "
                "CUDAExecutionProvider. Install the CUDA-enabled RF-DETR environment."
            )
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if wants_cuda else ["CPUExecutionProvider"])
        options = ort.SessionOptions()
        # Half-precision graphs emit one warning per unsupported CPU constant-fold
        # node. Extended optimizations retain common fusions while avoiding slow
        # layout rewrites for this fixed-shape detector graph.
        options.log_severity_level = 3
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        # ORT's default worker threads busy-spin between inference calls and contend
        # with torch/torchvision preprocessing in this process.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        try:
            self.session = ort.InferenceSession(onnx_path, sess_options=options, providers=providers)
        except Exception as exc:  # noqa: BLE001
            if device != "auto" or not wants_cuda:
                raise RuntimeError(f"Could not initialize ONNX Runtime on {device}: {exc}") from exc
            print(f"[WARN] CUDA session initialization failed ({exc}); retrying ONNX on CPU.")
            try:
                self.session = ort.InferenceSession(
                    onnx_path, sess_options=options, providers=["CPUExecutionProvider"]
                )
            except Exception as cpu_exc:  # noqa: BLE001
                raise RuntimeError(f"Could not initialize ONNX Runtime on CPU: {cpu_exc}") from cpu_exc
        self.input_name = self.session.get_inputs()[0].name
        _, _, h, w = self.session.get_inputs()[0].shape  # (batch, C, H, W)
        self.resolution = [int(h), int(w)]
        self.postprocess = PostProcess(num_select=300)

    def predict(self, image, threshold: float = 0.5, boundaries=None):
        batch_np, h, w = _rfdetr_preprocess(image, self.resolution)
        if boundaries is not None:
            boundaries.append(synchronized_time())
        outs = self.session.run(None, {self.input_name: batch_np})
        if boundaries is not None:
            boundaries.append(synchronized_time())
        named = {o.name: outs[i] for i, o in enumerate(self.session.get_outputs())}
        return _rfdetr_detections(named.get("dets", outs[0]), named.get("labels", outs[1]),
                                  h, w, threshold, self.postprocess)


class _OpenvinoRFDETR:
    """OpenVINO IR stand-in for ``RFDETR`` (detection), mirroring :class:`_OnnxRFDETR`.

    The IR is converted from the same ONNX, so inputs/outputs match; inference
    reuses the identical preprocessing and RF-DETR ``PostProcess``.
    """

    def __init__(self, xml_path: str, device: str = "cpu"):
        import openvino as ov
        from rfdetr.models.postprocess import PostProcess

        core = ov.Core()
        if str(device).startswith("cuda") and "GPU" not in core.available_devices:
            raise RuntimeError("OpenVINO GPU is unavailable for RF-DETR.")
        dev = "GPU" if (str(device) != "cpu" and "GPU" in core.available_devices) else "CPU"
        self.compiled = core.compile_model(core.read_model(xml_path), dev)
        _, _, h, w = self.compiled.input(0).shape  # (batch, C, H, W)
        self.resolution = [int(h), int(w)]
        self.postprocess = PostProcess(num_select=300)
        self._by_name = {nm: port for port in self.compiled.outputs for nm in port.get_names()}

    def predict(self, image, threshold: float = 0.5, boundaries=None):
        batch_np, h, w = _rfdetr_preprocess(image, self.resolution)
        if boundaries is not None:
            boundaries.append(synchronized_time())
        res = self.compiled(batch_np)
        if boundaries is not None:
            boundaries.append(synchronized_time())
        dets = res[self._by_name["dets"]] if "dets" in self._by_name else res[self.compiled.output(0)]
        logits = res[self._by_name["labels"]] if "labels" in self._by_name else res[self.compiled.output(1)]
        return _rfdetr_detections(dets, logits, h, w, threshold, self.postprocess)



def timed_prediction(model, image, threshold, boundaries):
    if isinstance(model, (_OnnxRFDETR, _OpenvinoRFDETR)):
        return model.predict(image, threshold, boundaries)

    from rfdetr._prediction.core import _predict_batch

    # Instrument the pinned RF-DETR runtime at its forward boundary while
    # retaining the library's preprocessing, mask decoding and label mapping.
    context = model._prediction_context()

    def forward(tensor):
        boundaries.append(synchronized_time(context.device))
        result = context.run(tensor)
        boundaries.append(synchronized_time(context.device))
        return result

    return _predict_batch(lambda: replace(context, run=forward), image, threshold, None, None, True, None)

def test(args: argparse.Namespace) -> None:
    """Run RF-DETR inference on a folder of images."""
    if args.model_path:  # non-interactive: explicit checkpoint from the CLI
        if not os.path.exists(args.model_path):
            print(f"[ERROR] Checkpoint not found: {args.model_path}")
            return
        weights = args.model_path
    else:
        weights = _select_checkpoint(args.model_dir)
    if not weights:
        return
    print(f"[INFO] Loading model from: {weights}")

    import cv2
    import supervision as sv
    from PIL import Image

    config = _read_config(args.commessa, args.modello)
    names = config.get("names", {}) or {}
    seg = is_segmentation(config.get("model", ""))
    device = args.device or ("cuda" if _cuda_available() else "cpu")
    task = "segmentation" if seg else "detection"
    # The engine is implied by the model file's extension: .onnx -> ONNX Runtime,
    # .xml -> OpenVINO (both detection only), otherwise the PyTorch .pth checkpoint.
    lower = str(weights).lower()
    if lower.endswith(COMPACT_ONNX_SUFFIX):
        if args.device and args.device.startswith("cuda"):
            raise SystemExit("Compact RF-DETR ONNX is CPU only.")
        device = "cpu"
    elif lower.endswith(".onnx") and args.device is None:
        import onnxruntime as ort
        device = "auto" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
    exported = lower.endswith((".onnx", ".xml"))
    if exported and seg:
        print("[ERROR] ONNX/OpenVINO test not supported for RF-DETR segmentation "
              "(detection only). Use the .pth checkpoint.")
        return
    started = synchronized_time()
    if lower.endswith(".onnx"):
        try:
            engine, model = "ONNX", load_onnx_model(weights, device=device)
        except RuntimeError as exc:
            print(f"[ERROR] {exc}")
            return
        if device == "cpu":
            import onnxruntime as ort
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                print("[WARN] CUDAExecutionProvider is unavailable; ONNX inference is running on CPU.")
    elif lower.endswith(".xml"):
        engine, model = "OpenVINO", _OpenvinoRFDETR(weights, device=device)
    else:
        from rfdetr import RFDETR
        engine, model = "PyTorch", RFDETR.from_checkpoint(weights, device=device)
    timing_device = device if engine == "PyTorch" else None
    load_ms = (synchronized_time(timing_device) - started) * 1000
    active_device = device
    if isinstance(model, _OnnxRFDETR):
        active_device = model.session.get_providers()[0]
    elif isinstance(model, _OpenvinoRFDETR):
        active_device = model.compiled.get_property("EXECUTION_DEVICES")
    timings = InferenceTimings()
    print(f"[INFO] Task: {task} | Engine: {engine} | "
          f"Inference on {active_device}.")
    direct_class_ids = False
    if engine in ("ONNX", "OpenVINO") and not names:
        names, direct_class_ids = _onnx_pretrained_names(weights)

    out_dir = Path(args.outputs_path)
    labels_dir = out_dir / "labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    mask_annotator = sv.MaskAnnotator()
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    images = _gather_images(args.images_path)
    if not images:
        print(f"[WARN] No image found in {args.images_path}")
        return

    for img_path in images:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"[WARN] Unreadable image, skipped: {img_path}")
            continue
        height, width = image.shape[:2]

        # 3-channel RGB (a path could load as RGBA/4-channel and predict() rejects it).
        start = synchronized_time(timing_device)
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        boundaries = []
        detections = timed_prediction(model, rgb, args.conf_thres, boundaries)
        end = synchronized_time(timing_device)
        pre_ms = (boundaries[0] - start) * 1000
        infer_ms = (boundaries[1] - boundaries[0]) * 1000
        post_ms = (end - boundaries[1]) * 1000
        first_pass = timings.warmup is None
        timings.add(pre_ms, infer_ms, post_ms)

        labels = [
            f"{_class_name(names, int(cls) if direct_class_ids else _to_yolo_class(cls))} {conf:.2f}"
            for cls, conf in zip(
                detections.class_id if detections.class_id is not None else [],
                detections.confidence if detections.confidence is not None else [],
            )
        ]
        annotated = image.copy()
        if seg and detections.mask is not None:
            annotated = mask_annotator.annotate(annotated, detections)
        annotated = box_annotator.annotate(annotated, detections)
        annotated = label_annotator.annotate(annotated, detections, labels)
        cv2.imwrite(str(out_dir / img_path.name), annotated)

        # Segmentation -> polygon labels; detection -> box labels.
        if seg:
            lines = _detections_to_yolo_seg(detections, width, height)
        else:
            lines = _detections_to_yolo(detections, width, height)
        with open(labels_dir / f"{img_path.stem}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        total_ms = pre_ms + infer_ms + post_ms
        warmup = " [first pass, excluded from average]" if first_pass else ""
        print(f"[INFO] {img_path.name}: {len(detections)} objects | "
              f"total {total_ms:.3f} ms "
              f"(preprocessing {pre_ms:.3f} ms, inference {infer_ms:.3f} ms, "
              f"postprocessing {post_ms:.3f} ms){warmup}")

    timings.save(out_dir, weights, engine, active_device, load_ms)
    print(f"[INFO] Test complete. Results saved to: {args.outputs_path}")


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    test(get_parser().parse_args())
