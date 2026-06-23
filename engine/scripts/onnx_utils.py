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
        logger(f"ATTENZIONE: impossibile importare onnx per metadati: {exc}")
        return False

    required = ("load", "save", "StringStringEntryProto")
    if not all(hasattr(onnx, name) for name in required):
        logger("ATTENZIONE: modulo onnx privo di API richieste (load/save). Metadati non aggiunti.")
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
        logger(f"ATTENZIONE: errore durante aggiunta metadati ONNX: {exc}")
        return False
