"""Export a trained RF-DETR ``.pth`` checkpoint to ONNX (Roboflow rfdetr).

``RFDETR.from_checkpoint`` infers the correct variant (nano/small/.../seg) from
the checkpoint itself, so no config lookup is needed. The ONNX is named
``<run>_best.onnx`` (from the run folder) to match the train-time naming and
stay discoverable by the model picker.

Usage::

    python export.py <commessa> <modello> <checkpoint.pth>
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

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

from config_paths import PATHS


def export_to_onnx(commessa: str, modello: str, checkpoint: str) -> Path:
    """Export ``checkpoint`` to ``onnx_models/<run>_best.onnx`` and return its path."""
    onnx_dir = Path(PATHS["artifacts"]) / commessa / modello / "onnx_models"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    run_name = Path(checkpoint).parent.name or Path(checkpoint).stem
    final_onnx = onnx_dir / f"{run_name}_best.onnx"
    export_dir = onnx_dir / f"{run_name}_export"

    from rfdetr import RFDETR

    model = RFDETR.from_checkpoint(str(checkpoint))
    # verbose=False: don't dump the whole ONNX graph to the console.
    model.export(output_dir=str(export_dir), opset_version=17, verbose=False)
    produced = sorted(export_dir.glob("*.onnx"))
    if not produced:
        raise FileNotFoundError(f"Nessun file ONNX prodotto in {export_dir}")
    os.replace(produced[0], final_onnx)
    shutil.rmtree(export_dir, ignore_errors=True)
    print(f"Conversione ONNX completata. Modello salvato in: {final_onnx}")
    return final_onnx


def main() -> int:
    parser = argparse.ArgumentParser(description="Export an RF-DETR checkpoint to ONNX.")
    parser.add_argument("commessa")
    parser.add_argument("modello")
    parser.add_argument("checkpoint", help="Path to the .pth checkpoint to export.")
    args = parser.parse_args()
    try:
        export_to_onnx(args.commessa, args.modello, args.checkpoint)
    except Exception as exc:  # noqa: BLE001
        print(f"--- ERRORE durante la conversione ONNX ---\nErrore: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
