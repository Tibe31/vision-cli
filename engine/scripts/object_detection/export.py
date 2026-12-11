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
    parser.add_argument("commessa")
    parser.add_argument("modello")
    parser.add_argument("checkpoint", help="Path to the .pt checkpoint to export.")
    args = parser.parse_args()

    onnx_dir = project_artifacts_path(args.commessa, args.modello) / "onnx_models"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{onnx_dir.parent.name}_best" if os.getenv("VISION_RUN_DIR") else Path(args.checkpoint).stem
    out_path = onnx_dir / f"{stem}.onnx"

    try:
        exported = Path(YOLO(str(args.checkpoint)).export(
            format="onnx", opset=12, imgsz=_imgsz(args.commessa, args.modello)))
        if not exported.exists():
            raise FileNotFoundError(f"ONNX file not found after export: {exported}")
        os.replace(exported, out_path)
        print(f"ONNX conversion complete. Model saved to: {out_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"--- ERROR during ONNX conversion ---\nError: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
