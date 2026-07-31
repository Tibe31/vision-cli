import os
import sys
from pathlib import Path

import pytest

# --- SETUP PERCORSI E IMPORT --- #
AI_ENGINE_ROOT = Path(__file__).parent.parent
SCRIPTS_PATH = AI_ENGINE_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH / 'openvino_export'))
sys.path.insert(0, str(SCRIPTS_PATH / 'onnx_export'))
sys.path.insert(0, str(SCRIPTS_PATH))

import config_paths
import export_openvino_model
import quant_openvino

# --- CONFIGURAZIONE DEI TEST --- #
TEST_COMMESSA = "1234"
TEST_MODELLO = "test_model"
ONNX_MODEL_NAME = "my_model.onnx"

@pytest.fixture
def safe_openvino_env(tmp_path_factory, monkeypatch):
    """Crea un ambiente di test isolato per il flusso OpenVINO."""
    tmp_project_root = tmp_path_factory.mktemp("ai_project_root")
    tmp_ai_data = tmp_project_root / "data"

    # Mock paths
    artifacts_path = tmp_ai_data / "artifacts"
    data_path = tmp_ai_data / "data"

    # Create mock project structure
    onnx_model_dir = artifacts_path / TEST_COMMESSA / TEST_MODELLO / "onnx_models"
    val_images_dir = data_path / TEST_COMMESSA / TEST_MODELLO / "dataset" / "val" / "images" / "0"
    os.makedirs(onnx_model_dir, exist_ok=True)
    os.makedirs(val_images_dir, exist_ok=True)

    # Create mock files
    (onnx_model_dir / ONNX_MODEL_NAME).touch()
    (val_images_dir / "dummy.png").touch()

    # Monkeypatch config_paths
    monkeypatch.setitem(config_paths.PATHS, "ai_projects_root", str(tmp_project_root))
    monkeypatch.setitem(config_paths.PATHS, "ai_data_root", str(tmp_ai_data))
    monkeypatch.setitem(config_paths.PATHS, "data", str(data_path))
    monkeypatch.setitem(config_paths.PATHS, "artifacts", str(artifacts_path))

    yield tmp_project_root

def test_export_openvino(safe_openvino_env, monkeypatch):
    """Testa l'esportazione in OpenVINO (conversione via API openvino)."""
    import openvino

    # The export converts through the OpenVINO Python API; mock those two calls
    # to write the IR without a real ONNX (the API itself is exercised for real
    # by test_quantization). convert_model returns a sentinel, save_model writes
    # the .xml where the exporter expects it.
    monkeypatch.setattr(openvino, "convert_model", lambda src: object())

    def fake_save_model(model, xml_path):
        p = Path(xml_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()

    monkeypatch.setattr(openvino, "save_model", fake_save_model)
    monkeypatch.setattr('builtins.input', lambda: "1")  # Select the first model

    # Call the main function of the export script
    sys.argv = ["", TEST_COMMESSA, TEST_MODELLO, "--stage", "select_and_export_openvino"]
    export_openvino_model.main()

    # Assert that the output directory and file were created
    openvino_model_dir = safe_openvino_env / "data" / "artifacts" / TEST_COMMESSA / TEST_MODELLO / "openvino_models" / Path(ONNX_MODEL_NAME).stem
    assert openvino_model_dir.is_dir()
    assert (openvino_model_dir / (Path(ONNX_MODEL_NAME).stem + ".xml")).is_file()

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
