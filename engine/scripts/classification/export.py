"""Export a trained classification checkpoint to ONNX (native torch).

Standalone counterpart of the in-training export: rebuilds the model from a
``.pt`` checkpoint and writes ``onnx_models/<stem>.onnx``. Non-interactive —
the checkpoint is chosen by the CLI and passed in.

Usage::

    python export.py <commessa> <modello> <checkpoint.pt>
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure the shared scripts/ dir is importable (config_paths) and the local
# classification package (model.*) resolves from this script's dir.
scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

import torch
from config_paths import PATHS
from model.image_classification_model import ImageClassificationModel


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a classification checkpoint to ONNX.")
    parser.add_argument("commessa")
    parser.add_argument("modello")
    parser.add_argument("checkpoint", help="Path to the .pt checkpoint to export.")
    args = parser.parse_args()

    onnx_dir = Path(PATHS["artifacts"]) / args.commessa / args.modello / "onnx_models"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    out_path = onnx_dir / f"{Path(args.checkpoint).stem}.onnx"

    try:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        h, w, c = (int(x) for x in state["input_shape"])
        cfg = {"model": {"input_shape": state["input_shape"], "num_classes": int(state["num_classes"]),
                         "dropout": 0.0, "gaussian_noise": 0.0}}
        model = ImageClassificationModel(cfg, pretrained=False)
        model.load_state_dict(state["state_dict"])
        model.eval()
        torch.onnx.export(
            model, torch.randn(1, c, h, w), str(out_path),
            input_names=["input"], output_names=["output"], opset_version=12,
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        )
        print(f"Conversione ONNX completata. Modello salvato in: {out_path}")
    except Exception as exc:  # noqa: BLE001
        print(f"--- ERRORE durante la conversione ONNX ---\nErrore: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
