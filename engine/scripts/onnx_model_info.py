"""Print normalized backend metadata for an ONNX model as JSON."""

import json
import sys
from pathlib import Path

import onnx


def inspect_model(path: Path) -> dict:
    model = onnx.load(str(path), load_external_data=False)
    metadata = {item.key: item.value for item in model.metadata_props}
    rfdetr = metadata.get("rfdetr_inference")
    if rfdetr:
        details = json.loads(rfdetr)
        return {"backend": "object_detection_rfdetr", "task": details.get("task", "detect"),
                "variant": details.get("variant")}

    task = metadata.get("task")
    if metadata.get("names") and task in {"detect", "segment", "classify", "pose", "obb"}:
        return {"backend": "object_detection", "task": task,
                "variant": metadata.get("model", path.stem)}

    producer = (model.producer_name or "").lower()
    if "ultralytics" in producer:
        return {"backend": "object_detection", "task": task or "detect",
                "variant": metadata.get("model", path.stem)}
    raise ValueError("ONNX metadata does not identify a supported detector backend.")


if __name__ == "__main__":
    try:
        print(json.dumps(inspect_model(Path(sys.argv[1]))))
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": str(exc)}))
        raise SystemExit(1) from None
