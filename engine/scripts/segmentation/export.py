"""Export a trained segmentation ``.ckpt`` to ONNX.

Thin wrapper: writes a temporary config carrying the checkpoint path (absolute,
so it holds even when the data root lives outside the repo) and delegates to the
architecture-aware ``segmentation/onnx/convert_to_onnx.py``. Non-interactive —
the checkpoint is chosen by the CLI and passed in.

Usage::

    python export.py <commessa> <modello> <checkpoint.ckpt>
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import PATHS


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a segmentation checkpoint to ONNX.")
    parser.add_argument("commessa")
    parser.add_argument("modello")
    parser.add_argument("checkpoint", help="Path to the .ckpt checkpoint to export.")
    args = parser.parse_args()

    cfg_path = Path(PATHS["data"]) / args.commessa / args.modello / "config.yaml"
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    config["inference"] = {"model_path": os.path.abspath(args.checkpoint)}

    out_dir = Path(PATHS["artifacts"]) / args.commessa / args.modello / "onnx_models"
    out_dir.mkdir(parents=True, exist_ok=True)

    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            yaml.dump(config, f)
            tmp = f.name
        cmd = [sys.executable, PATHS["segmentation_export"], "--config", tmp, "--output_dir", str(out_dir)]
        subprocess.run(cmd, check=True)
        print(f"Conversione ONNX completata in: {out_dir}")
    except subprocess.CalledProcessError as exc:
        print(f"--- ERRORE durante la conversione ONNX (rc={exc.returncode}) ---", file=sys.stderr)
        return 1
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
