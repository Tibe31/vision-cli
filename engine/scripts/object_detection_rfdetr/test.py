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
import os
import sys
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

from config_paths import PATHS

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
    print("Checkpoint disponibili. Scegli quale usare:")
    print(separator)
    for i, path in enumerate(candidates):
        print(f"  [{i + 1}] {path.parent.name}/{path.name}")
    print(separator)
    while True:
        try:
            choice = input(f"Inserisci il numero (1-{len(candidates)}) o premi Invio per annullare: ")
        except (KeyboardInterrupt, EOFError):
            print("\nSelezione annullata.")
            return None
        if not choice.strip():
            print("\nSelezione annullata.")
            return None
        try:
            idx = int(choice)
        except ValueError:
            print("Input non valido. Inserisci un numero.")
            continue
        if 1 <= idx <= len(candidates):
            return str(candidates[idx - 1])
        print(f"Numero non valido. Inserisci un numero tra 1 e {len(candidates)}.")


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
    cfg_path = Path(PATHS["data"]) / commessa / modello / "config.yaml"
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


class _OnnxRFDETR:
    """ONNX-Runtime stand-in for ``RFDETR`` with a matching ``predict`` (detection).

    Reproduces ``RFDETR.predict`` exactly for detection: the same preprocessing
    (``to_tensor`` -> resize to the model resolution -> ImageNet normalize), the
    exported ``dets``/``labels`` outputs fed through RF-DETR's official
    ``PostProcess``, and the same ``scores > threshold`` filter — so the returned
    ``sv.Detections`` (xyxy, confidence, class_id) match the checkpoint path and
    the rest of this script is unchanged. Segmentation masks are not produced.
    """

    MEANS = (0.485, 0.456, 0.406)
    STDS = (0.229, 0.224, 0.225)

    def __init__(self, onnx_path: str, device: str = "cpu"):
        import onnxruntime as ort
        from rfdetr.models.postprocess import PostProcess

        providers = ["CPUExecutionProvider"]
        if str(device) != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        _, _, h, w = self.session.get_inputs()[0].shape  # (batch, C, H, W)
        self.resolution = [int(h), int(w)]
        self.postprocess = PostProcess(num_select=300)

    def predict(self, image, threshold: float = 0.5):
        import numpy as np
        import supervision as sv
        import torch
        import torchvision.transforms.functional as F
        from PIL import Image

        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))
        t = F.to_tensor(image.convert("RGB"))  # [0,1], CHW
        h, w = t.shape[1:]
        batch = F.normalize(F.resize(t, self.resolution).unsqueeze(0), self.MEANS, self.STDS)
        outs = self.session.run(None, {self.input_name: batch.numpy()})
        named = {o.name: outs[i] for i, o in enumerate(self.session.get_outputs())}
        predictions = {
            "pred_boxes": torch.from_numpy(np.asarray(named.get("dets", outs[0]))),
            "pred_logits": torch.from_numpy(np.asarray(named.get("labels", outs[1]))),
        }
        result = self.postprocess(predictions, target_sizes=torch.tensor([[h, w]]))[0]
        scores, labels, boxes = result["scores"], result["labels"], result["boxes"]
        keep = scores > threshold
        return sv.Detections(
            xyxy=boxes[keep].float().cpu().numpy(),
            confidence=scores[keep].float().cpu().numpy(),
            class_id=labels[keep].cpu().numpy(),
        )


def test(args: argparse.Namespace) -> None:
    """Run RF-DETR inference on a folder of images."""
    if args.model_path:  # non-interactive: explicit checkpoint from the CLI
        if not os.path.exists(args.model_path):
            print(f"[ERRORE] Checkpoint non trovato: {args.model_path}")
            return
        weights = args.model_path
    else:
        weights = _select_checkpoint(args.model_dir)
    if not weights:
        return
    print(f"[INFO] Caricamento modello da: {weights}")

    import cv2
    import supervision as sv
    from PIL import Image

    config = _read_config(args.commessa, args.modello)
    names = config.get("names", {}) or {}
    seg = is_segmentation(config.get("model", ""))
    device = args.device or ("cuda" if _cuda_available() else "cpu")
    task = "segmentation" if seg else "detection"
    # The engine is implied by the model file's extension: .onnx -> ONNX Runtime
    # (detection only), otherwise the PyTorch .pth checkpoint.
    use_onnx = str(weights).lower().endswith(".onnx")
    if use_onnx and seg:
        print("[ERRORE] Test ONNX non supportato per la segmentation RF-DETR "
              "(solo detection). Usa il checkpoint .pth.")
        return
    engine = "ONNX" if use_onnx else "PyTorch"
    print(f"[INFO] Task: {task} | Engine: {engine} | "
          f"Inferenza su {'GPU' if device != 'cpu' else 'CPU'} (device={device}).")
    if use_onnx:
        model = _OnnxRFDETR(weights, device=device)
    else:
        from rfdetr import RFDETR
        model = RFDETR.from_checkpoint(weights, device=device)

    out_dir = Path(args.outputs_path)
    labels_dir = out_dir / "labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    mask_annotator = sv.MaskAnnotator()
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    images = _gather_images(args.images_path)
    if not images:
        print(f"[ATTENZIONE] Nessuna immagine trovata in {args.images_path}")
        return

    for img_path in images:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"[WARN] Immagine illeggibile, saltata: {img_path}")
            continue
        height, width = image.shape[:2]

        # 3-channel RGB (a path could load as RGBA/4-channel and predict() rejects it).
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        detections = model.predict(rgb, threshold=args.conf_thres)

        labels = [
            f"{_class_name(names, _to_yolo_class(cls))} {conf:.2f}"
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

    print(f"[INFO] Test completato. Risultati salvati in: {args.outputs_path}")


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    test(get_parser().parse_args())
