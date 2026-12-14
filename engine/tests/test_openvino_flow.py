import sys
import types
from pathlib import Path

import pytest

# --- SETUP PERCORSI E IMPORT --- #
AI_ENGINE_ROOT = Path(__file__).parent.parent
SCRIPTS_PATH = AI_ENGINE_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH / 'openvino_export'))
sys.path.insert(0, str(SCRIPTS_PATH / 'onnx_export'))
sys.path.insert(0, str(SCRIPTS_PATH))

import export_openvino_model
import quant_openvino

TEST_MODELLO = "test_model"

def test_export_openvino(tmp_path, monkeypatch):
    """An explicit ONNX source produces a matching XML/BIN pair."""
    import openvino

    source = tmp_path / "model.onnx"
    source.touch()
    output = tmp_path / "ir" / "model.xml"
    monkeypatch.setattr(openvino, "convert_model", lambda src: object())

    def fake_save_model(model, xml_path, compress_to_fp16):
        assert compress_to_fp16 is False
        p = Path(xml_path)
        p.touch()
        p.with_suffix(".bin").touch()

    monkeypatch.setattr(openvino, "save_model", fake_save_model)
    inspector = types.ModuleType("onnx_model_info")
    inspector.inspect_model = lambda path: {"backend": "object_detection_rfdetr",
                                            "task": "detect", "names": {"1": "person"}}
    monkeypatch.setitem(sys.modules, "onnx_model_info", inspector)
    sys.argv = ["", "--source", str(source), "--output", str(output), "--precision", "fp32"]
    export_openvino_model.main()
    assert output.is_file()
    assert output.with_suffix(".bin").is_file()
    assert '"object_detection_rfdetr"' in output.with_suffix(".json").read_text()


def test_yolo_calibration_preserves_aspect_ratio_with_letterbox():
    from PIL import Image

    image = Image.new("RGB", (40, 20), "red")
    tensor = quant_openvino.yolo_preprocess(image, 64, 64)
    assert tuple(tensor.shape) == (3, 64, 64)
    assert float(tensor[:, 0, 0].mean()) == pytest.approx(114 / 255)
    assert float(tensor[0, 32, 32]) == pytest.approx(1.0)

@pytest.mark.parametrize("normalization", ["imagenet", "zero_one"])
def test_quantization(monkeypatch, tmp_path, normalization):
    """La pipeline di quantizzazione gira su un IR reale minimale.

    Costruisce un vero modello OpenVINO 1x3x224x224 (esercitando per davvero il
    rilevamento di layout/input-size e la costruzione della pipeline di
    calibrazione, in entrambi i profili di normalizzazione) e mocka soltanto la
    chiamata costosa ``nncf.quantize``.
    """
    import openvino as ov
    import openvino.runtime.opset13 as ops
    from PIL import Image

    # Real minimal IR model.
    param = ops.parameter([1, 3, 224, 224], name="input")
    model = ov.Model([ops.relu(param)], [param])
    model_path = tmp_path / "openvino_models" / "tiny.xml"
    model_path.parent.mkdir(parents=True)
    ov.save_model(model, str(model_path))
    model_path.with_suffix(".json").write_text('{"backend": "object_detection"}', encoding="utf-8")

    # Real calibration image (the torchvision transform pipeline opens it).
    val_dir = tmp_path / "val_images"
    val_dir.mkdir()
    Image.new("RGB", (32, 32), "white").save(val_dir / "img.png")

    # Mock only the expensive NNCF call.
    monkeypatch.setattr("nncf.quantize", lambda model, dataset: model)

    output_dir = tmp_path / "quantized"
    sys.argv = [
        "", "--model", str(model_path), "--val_dataset", str(val_dir),
        "--output_dir", str(output_dir), "--model_name", TEST_MODELLO,
        "--normalization", normalization,
    ]
    quant_openvino.main()

    assert (output_dir / f"{TEST_MODELLO}_quantized.xml").is_file()
    assert (output_dir / f"{TEST_MODELLO}_quantized.json").read_text(encoding="utf-8") == (
        '{"backend": "object_detection"}'
    )


@pytest.mark.parametrize("bad_val", ["", "does_not_exist"])
def test_quantization_rejects_empty_dataset(monkeypatch, tmp_path, bad_val):
    """An empty/missing calibration path must abort, not scan the CWD.

    ``Path("").rglob(...)`` resolves to ``.`` and would recursively collect
    every image under the working directory, silently calibrating INT8 on
    unrelated data. The guard must turn that into a clean ``SystemExit``.
    """
    import openvino as ov
    import openvino.runtime.opset13 as ops

    param = ops.parameter([1, 3, 224, 224], name="input")
    model = ov.Model([ops.relu(param)], [param])
    model_path = tmp_path / "openvino_models" / "tiny.xml"
    model_path.parent.mkdir(parents=True)
    ov.save_model(model, str(model_path))

    # Fail loudly if quantization is ever reached with a bogus dataset.
    monkeypatch.setattr(
        "nncf.quantize",
        lambda *a, **k: pytest.fail("quantize() ran despite an invalid dataset"),
    )

    val_arg = bad_val if bad_val != "does_not_exist" else str(tmp_path / "nope")
    sys.argv = [
        "", "--model", str(model_path), "--val_dataset", val_arg,
        "--output_dir", str(tmp_path / "quantized"), "--model_name", TEST_MODELLO,
    ]
    with pytest.raises(SystemExit):
        quant_openvino.main()
