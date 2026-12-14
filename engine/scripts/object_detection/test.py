"""Object-detection / segmentation inference entry point (Ultralytics YOLO).

Thin wrapper around ``YOLO.predict``. Interactively selects a trained ``.pt``
checkpoint, runs inference on a folder of images, and saves annotated images
plus YOLO-format ``.txt`` labels to the output directory.

Usage::

    python test.py <commessa> <modello> <images_path> <outputs_path> <model_dir> [--conf-thres 0.25]
"""

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

# Ensure the shared scripts/ directory is importable (config_paths, shared_utils).
scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import project_config_path
from inference_timing import InferenceTimings, synchronized_time
from shared_utils import select_model_interactively

# Disable Ultralytics' runtime auto-install (hangs offline / on flaky networks);
# the env already pins everything needed. Must precede the ultralytics import.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO  # noqa: E402


def get_parser() -> argparse.ArgumentParser:
    """Return the CLI argument parser."""
    parser = argparse.ArgumentParser(description="YOLO inference (Ultralytics).")
    parser.add_argument("commessa", help="Project number (e.g. 1230)")
    parser.add_argument("modello", help="Station/model name (e.g. st1)")
    parser.add_argument("images_path", help="Directory of test images.")
    parser.add_argument("outputs_path", help="Output directory for results.")
    parser.add_argument("model_dir", help="Directory containing the trained checkpoint(s).")
    parser.add_argument("--conf-thres", type=float, default=0.25, help="Confidence threshold (0-1).")
    parser.add_argument("--device", default=None, help="cuda device, e.g. 0 or cpu")
    parser.add_argument("--input-size", nargs=2, type=int, metavar=("H", "W"),
                        help="Override PyTorch checkpoint inference size (height width).")
    parser.add_argument("--model-path", default=None,
                        help="Checkpoint (.pt) to use; skips the interactive selection.")
    return parser


def _imgsz_from_config(commessa: str, modello: str):
    """Read the inference image size from the project config.yaml, if present."""
    cfg_path = project_config_path(commessa, modello)
    if not cfg_path.exists():
        return None
    try:
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return None
    imgsz = cfg.get("imgsz", cfg.get("img"))
    if isinstance(imgsz, (list, tuple)):
        return [int(x) for x in imgsz]
    return int(imgsz) if imgsz is not None else None


def _read_config(commessa: str, modello: str) -> dict:
    """Load the project config.yaml (or {} if missing/invalid)."""
    cfg_path = project_config_path(commessa, modello)
    try:
        with open(cfg_path) as f:
            return yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return {}


def _openvino_model_dir(xml_path: str, imgsz, names: dict, task: str) -> str:
    """Wrap a plain OpenVINO IR into an Ultralytics ``*_openvino_model`` folder.

    Ultralytics loads OpenVINO from a directory named ``*_openvino_model`` holding
    ``<stem>.xml``/``.bin`` and a ``metadata.yaml`` (it rejects a bare ``.xml``).
    The platform's IR is produced by ``mo``/``ovc`` (a plain ``.xml``), so we copy
    it into that layout with a synthesised metadata and let Ultralytics run the
    OpenVINO backend — reusing its decode/NMS. Returns the folder path.
    """
    import atexit
    import shutil
    import tempfile

    xml = Path(xml_path)
    tmp_root = tempfile.mkdtemp()
    # The wrapper dir is scratch: remove the whole tree when the process exits
    # (it was leaking one temp dir per OpenVINO test otherwise).
    atexit.register(shutil.rmtree, tmp_root, ignore_errors=True)
    dst = Path(tmp_root) / f"{xml.stem}_openvino_model"
    dst.mkdir(parents=True)
    shutil.copy(xml, dst / xml.name)
    shutil.copy(xml.with_suffix(".bin"), dst / f"{xml.stem}.bin")
    sizes = imgsz if isinstance(imgsz, (list, tuple)) else [imgsz or 640, imgsz or 640]
    meta = {"task": task, "stride": 32, "batch": 1,
            "imgsz": [int(sizes[0]), int(sizes[-1])], "names": dict(names or {0: "oggetto"})}
    with open(dst / "metadata.yaml", "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    return str(dst)


def test(args: argparse.Namespace) -> None:
    """Run YOLO inference on a folder of images."""
    if args.model_path:  # non-interactive: explicit checkpoint from the CLI
        if not os.path.exists(args.model_path):
            print(f"[ERROR] Checkpoint not found: {args.model_path}")
            return
        weights = args.model_path
    else:
        weights = select_model_interactively(args.model_dir, file_extension=".pt")
    if not weights:
        return
    print(f"[INFO] Loading model from: {weights}")

    # Engine from the extension: .onnx and OpenVINO IR (.xml) run natively in
    # Ultralytics. A bare IR must first be wrapped into an *_openvino_model folder.
    weights_l = str(weights).lower()
    model_task = None
    if weights_l.endswith(".xml"):
        cfg = _read_config(args.commessa, args.modello)
        try:
            info = json.loads(Path(weights).with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info = {}
        task = info.get("task") or ("segment" if "seg" in str(cfg.get("model", "")).lower()
                                    else "detect")
        model_task = task
        names = info.get("names") or cfg.get("names", {})
        names = {int(key): value for key, value in names.items()}
        image_size = info.get("imgsz") or _imgsz_from_config(args.commessa, args.modello)
        weights = _openvino_model_dir(
            weights, image_size, names, task)
        print("[INFO] Engine: OpenVINO")
    elif weights_l.endswith(".onnx"):
        print("[INFO] Engine: ONNX")

    # Ultralytics saves to <project>/<name>; map that onto outputs_path itself
    # (parent + basename) so results land directly in outputs_path, matching
    # the previous pipeline contract instead of an extra "predict/" subfolder.
    out = Path(args.outputs_path)
    predict_kwargs = dict(
        source=args.images_path,
        conf=args.conf_thres,
        project=str(out.parent),
        name=out.name,
        exist_ok=True,
        save=True,
        save_txt=True,
        verbose=False,
    )
    imgsz = args.input_size or _imgsz_from_config(args.commessa, args.modello)
    if imgsz is not None:
        predict_kwargs["imgsz"] = imgsz
    # Resolve the device explicitly (Ultralytics would auto-select) so the
    # actual compute device is visible instead of silently chosen.
    import torch
    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda"):
        device = 0
    if weights_l.endswith(".onnx"):
        import onnxruntime as ort
        has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
        if device != "cpu" and not has_cuda:
            if args.device is not None:
                raise SystemExit("CUDAExecutionProvider is unavailable for this YOLO ONNX model.")
            device = "cpu"
    if weights_l.endswith(".xml") and args.device is None:
        device = "cpu"
    elif weights_l.endswith(".xml") and device != "cpu":
        raise SystemExit("CUDA device selection is unavailable for OpenVINO; select cpu or auto.")
    predict_kwargs["device"] = device
    on_gpu = device != "cpu"
    print(f"[INFO] Inference on {'GPU' if on_gpu else 'CPU'} (device={device}).")

    os.makedirs(args.outputs_path, exist_ok=True)
    started = synchronized_time()
    model = YOLO(weights, task=model_task) if model_task else YOLO(weights)
    load_ms = (synchronized_time() - started) * 1000
    timings = InferenceTimings()
    for result in model.predict(stream=True, **predict_kwargs):
        timings.add(result.speed["preprocess"], result.speed["inference"], result.speed["postprocess"])
    active_device = model.predictor.device if model.predictor is not None else device
    engine = {".onnx": "ONNX", ".xml": "OpenVINO"}.get(Path(weights_l).suffix, "PyTorch")
    timings.save(out, args.model_path or weights, engine, active_device, load_ms)
    print(f"[INFO] Test complete. Results saved to: {args.outputs_path}")


if __name__ == "__main__":
    test(get_parser().parse_args())
