"""Export a trained YOLO ``.pt`` checkpoint to ONNX (Ultralytics).

Standalone counterpart of the in-training export; works for detection and
``-seg`` models alike. The inference image size is read from the project
config.yaml (no prompt) so the flow is non-interactive.

Usage::

    python export.py <commessa> <modello> <checkpoint.pt>
"""

import argparse
import os
import sys
from pathlib import Path

import yaml

scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import project_artifacts_path, project_config_path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from pretrained_cache import cache_cwd  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def _imgsz(commessa: str, modello: str):
    cfg_path = project_config_path(commessa, modello)
    try:
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return 640
    return cfg.get("imgsz", cfg.get("img", 640))


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a YOLO checkpoint to ONNX.")
    parser.add_argument("commessa", nargs="?")
    parser.add_argument("modello", nargs="?")
    parser.add_argument("checkpoint", nargs="?", help="Path to the .pt checkpoint to export.")
    parser.add_argument("--pretrained", help="Pretrained Ultralytics weight name, such as yolo11n.pt.")
    parser.add_argument("--task", choices=("detection", "segmentation"), default="detection")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    try:
        if args.pretrained:
            if not args.output or any((args.commessa, args.modello, args.checkpoint)):
                parser.error("--pretrained requires --output and takes no project or checkpoint")
            model_name = args.pretrained
            if not Path(model_name).suffix:
                model_name += ".pt"
            if args.task == "segmentation" and "-seg" not in model_name.lower():
                model_name = f"{Path(model_name).stem}-seg{Path(model_name).suffix}"
            out_path = args.output.resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            image_size = 640
            with cache_cwd():
                model = YOLO(model_name)
        else:
            if not all((args.commessa, args.modello, args.checkpoint)) or args.output:
                parser.error("Provide a project, model and checkpoint, or use --pretrained with --output")
            onnx_dir = project_artifacts_path(args.commessa, args.modello) / "onnx_models"
            onnx_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{onnx_dir.parent.name}_best" if os.getenv("VISION_RUN_DIR") else Path(args.checkpoint).stem
            out_path = onnx_dir / f"{stem}.onnx"
            model = YOLO(str(args.checkpoint))
            image_size = _imgsz(args.commessa, args.modello)
        exported = Path(model.export(format="onnx", opset=12, imgsz=image_size))
        if not exported.exists():
            raise FileNotFoundError(f"ONNX file not found after export: {exported}")
        if exported.resolve() != out_path.resolve():
            os.replace(exported, out_path)
        print(f"ONNX conversion complete. Model saved to: {out_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"--- ERROR during ONNX conversion ---\nError: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
