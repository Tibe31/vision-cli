"""Export a trained RF-DETR ``.pth`` checkpoint to ONNX (Roboflow rfdetr).

``RFDETR.from_checkpoint`` infers the correct variant (nano/small/.../seg) from
the checkpoint itself. Official Atto, Femto and Pico weights without architecture
metadata are loaded with their variant class after checking the registered digest.
The ONNX is named
``<run>_best.onnx`` (from the run folder) to match the train-time naming and
stay discoverable by the model picker.

Usage::

    python export.py <commessa> <modello> <checkpoint.pth>
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# RF-DETR prints Unicode tables; force UTF-8 so the Windows cp1252 codepage does
# not crash the export with UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import project_artifacts_path

from object_detection_rfdetr.variants import COMPACT_ONNX_SUFFIX, DETECTION_VARIANTS


def _load_for_export(checkpoint: str, compact_cpu: bool):
    import rfdetr

    options = {"device": "cpu"} if compact_cpu else {}
    try:
        return rfdetr.RFDETR.from_checkpoint(checkpoint, **options)
    except ValueError as exc:
        path = Path(checkpoint)
        size = path.stem.removeprefix("rf-detr-")
        if ("records no 'args' or 'model_config'" not in str(exc)
                or size not in ("atto", "femto", "pico")):
            raise
        from rfdetr_plus.assets.model_weights import ModelWeights

        expected = ModelWeights.get_md5(path.name)
        digest = hashlib.md5()
        with path.open("rb") as weights:
            for block in iter(lambda: weights.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise
        variant = getattr(rfdetr, DETECTION_VARIANTS[size])
        return variant(pretrain_weights=str(path.resolve()), **options)


def export_to_onnx(commessa: str, modello: str, checkpoint: str, *,
                   compact_cpu: bool = False, size_limit_bytes: int | None = None) -> Path:
    """Export the checkpoint in standard or compact CPU ONNX format and return its path."""
    onnx_dir = project_artifacts_path(commessa, modello) / "onnx_models"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    if os.getenv("VISION_RUN_DIR"):
        run_name = onnx_dir.parent.name
    else:
        run_name = Path(checkpoint).parent.name or Path(checkpoint).stem
    suffix = COMPACT_ONNX_SUFFIX if compact_cpu else "_best.onnx"
    model = _load_for_export(str(checkpoint), compact_cpu)
    return _export_model(model, onnx_dir / f"{run_name}{suffix}", compact_cpu, size_limit_bytes)


def _export_model(model, output: Path, compact_cpu: bool, size_limit_bytes: int | None) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    if compact_cpu:
        export_cpu = getattr(model, "export_cpu_onnx", None)
        if export_cpu is None:
            raise ValueError("Compact CPU ONNX requires RF-DETR Atto, Femto, or Pico.")
        return Path(export_cpu(output.parent, output_name=output.name, size_limit_bytes=size_limit_bytes))
    with TemporaryDirectory(dir=output.parent) as scratch:
        model.export(output_dir=scratch, opset_version=17, verbose=False)
        files = sorted(Path(scratch).glob("*.onnx"))
        if not files:
            raise FileNotFoundError(f"No ONNX file produced in {scratch}")
        os.replace(files[0], output)
    print(f"ONNX conversion complete. Model saved to: {output}")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Export an RF-DETR checkpoint to ONNX.")
    parser.add_argument("commessa", nargs="?")
    parser.add_argument("modello", nargs="?")
    parser.add_argument("--pretrained", choices=DETECTION_VARIANTS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("checkpoint", nargs="?", help="Path to the .pth checkpoint to export.")
    parser.add_argument("--compact-cpu", action="store_true", help="Export compact batch-1 CPU ONNX.")
    parser.add_argument("--size-limit-bytes", type=int, help="Maximum compact ONNX file size in bytes.")
    args = parser.parse_args()
    if args.size_limit_bytes is not None and (not args.compact_cpu or args.size_limit_bytes <= 0):
        parser.error("--size-limit-bytes requires --compact-cpu and a positive value.")
    try:
        if args.pretrained:
            if not args.output or any((args.commessa, args.modello, args.checkpoint)):
                parser.error("--pretrained requires --output and takes no project or checkpoint")
            import rfdetr

            variant = getattr(rfdetr, DETECTION_VARIANTS[args.pretrained])
            model = variant(device="cpu")
            path = _export_model(model, args.output, args.compact_cpu, args.size_limit_bytes)
        else:
            if not all((args.commessa, args.modello, args.checkpoint)) or args.output:
                parser.error("Provide a project, model and checkpoint, or use --pretrained with --output")
            path = export_to_onnx(args.commessa, args.modello, args.checkpoint,
                                  compact_cpu=args.compact_cpu, size_limit_bytes=args.size_limit_bytes)
        if args.compact_cpu:
            print(f"Compact CPU ONNX saved to: {path} ({path.stat().st_size} bytes)")
    except Exception as exc:  # noqa: BLE001
        print(f"--- ERROR during ONNX conversion ---\nError: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
