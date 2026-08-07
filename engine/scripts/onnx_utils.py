import importlib


def add_onnx_metadata(onnx_path, metadata, logger=print):
    """
    Safely add metadata to an ONNX file.

    Returns True on success, False if metadata could not be added.
    """
    if not metadata:
        return False

    try:
        onnx = importlib.import_module("onnx")
    except Exception as exc:
        logger(f"[WARN] cannot import onnx for metadata: {exc}")
        return False

    required = ("load", "save", "StringStringEntryProto")
    if not all(hasattr(onnx, name) for name in required):
        logger("[WARN] onnx module lacks the required API (load/save). Metadata not added.")
        return False

    try:
        model = onnx.load(onnx_path)
        for key, value in metadata.items():
            if value is None:
                continue
            model.metadata_props.append(onnx.StringStringEntryProto(key=str(key), value=str(value)))
        onnx.save(model, onnx_path)
        return True
    except Exception as exc:
        logger(f"[WARN] error while adding ONNX metadata: {exc}")
        return False
