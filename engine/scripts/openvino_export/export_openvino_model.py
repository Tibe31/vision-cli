"""Convert a standard ONNX model to an OpenVINO IR (.xml and .bin)."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


def convert(source: Path, output: Path, precision: str = "fp16") -> Path:
    if not source.is_file() or source.suffix.lower() != ".onnx":
        raise ValueError(f"Source ONNX model not found: {source}")
    if output.suffix.lower() != ".xml":
        raise ValueError("OpenVINO output must have the .xml extension.")
    if precision not in {"fp32", "fp16"}:
        raise ValueError("OpenVINO IR precision must be fp32 or fp16.")

    import openvino as ov

    scripts = str(Path(__file__).resolve().parents[1])
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from onnx_model_info import inspect_model

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        temporary_xml = Path(scratch) / output.name
        ov.save_model(ov.convert_model(str(source)), str(temporary_xml),
                      compress_to_fp16=precision == "fp16")
        os.replace(temporary_xml.with_suffix(".bin"), output.with_suffix(".bin"))
        os.replace(temporary_xml, output)
    try:
        info = inspect_model(source)
    except ValueError:
        info = None
    sidecar = output.with_suffix(".json")
    if info is not None:
        sidecar.write_text(json.dumps(info, indent=2), encoding="utf-8")
    elif sidecar.exists():
        sidecar.unlink()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Standard ONNX source model.")
    parser.add_argument("--output", type=Path, required=True, help="Destination OpenVINO .xml file.")
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp16",
                        help="IR weight precision (default: fp16).")
    args = parser.parse_args()
    output = convert(args.source, args.output, args.precision)
    print(f"OpenVINO {args.precision.upper()} saved to: {output}")


if __name__ == "__main__":
    main()
