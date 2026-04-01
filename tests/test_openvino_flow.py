import pytest
import subprocess
import os
from pathlib import Path
import sys
from unittest.mock import Mock

# --- SETUP PERCORSI E IMPORT --- #
AI_ENGINE_ROOT = Path(__file__).parent.parent
SCRIPTS_PATH = AI_ENGINE_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH / 'openvino'))
sys.path.insert(0, str(SCRIPTS_PATH / 'onnx'))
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
    tmp_ai_data = tmp_project_root / "arche-data"
    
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
    """Testa l'esportazione in OpenVINO."""
    
    def mock_subprocess_run(command, **kwargs):
        # Simulate 'mo' command creating the output directory and a dummy model file
        if command[0] == 'mo':
            output_dir = Path(command[command.index("--output_dir") + 1])
            os.makedirs(output_dir, exist_ok=True)
            (output_dir / (Path(ONNX_MODEL_NAME).stem + ".xml")).touch()
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)
    monkeypatch.setattr('builtins.input', lambda: "1") # Select the first model

    # Call the main function of the export script
    sys.argv = ["", TEST_COMMESSA, TEST_MODELLO, "--stage", "select_and_export_openvino"]
    export_openvino_model.main()

    # Assert that the output directory and file were created
    openvino_model_dir = safe_openvino_env / "arche-data" / "artifacts" / TEST_COMMESSA / TEST_MODELLO / "openvino_models" / Path(ONNX_MODEL_NAME).stem
    assert openvino_model_dir.is_dir()
    assert (openvino_model_dir / (Path(ONNX_MODEL_NAME).stem + ".xml")).is_file()

def test_quantization(safe_openvino_env, monkeypatch):
    """Testa la quantizzazione del modello."""

    # Create a dummy OpenVINO model for input
    openvino_model_dir = safe_openvino_env / "arche-data" / "artifacts" / TEST_COMMESSA / TEST_MODELLO / "openvino_models" / Path(ONNX_MODEL_NAME).stem
    os.makedirs(openvino_model_dir, exist_ok=True)
    openvino_model_path = openvino_model_dir / (Path(ONNX_MODEL_NAME).stem + ".xml")
    openvino_model_path.touch()

    def mock_quantize(model, calibration_dataset):
        # This is a mock of nncf.quantize
        return model # Just return the model

    # Create a mock model object
    mock_model = Mock()
    mock_model.input.return_value.shape = [1, 3, 224, 224]

    # We need to mock ov.Core and nncf.quantize
    monkeypatch.setattr("openvino.runtime.Core.read_model", lambda self, path: mock_model)
    monkeypatch.setattr("nncf.quantize", mock_quantize)
    monkeypatch.setattr("openvino.save_model", lambda model, path: Path(path).touch())

    # Call the main function of the quantization script
    val_dataset_path = safe_openvino_env / "arche-data" / "data" / TEST_COMMESSA / TEST_MODELLO / "dataset" / "val" / "images"
    output_dir = safe_openvino_env / "arche-data" / "artifacts" / TEST_COMMESSA / TEST_MODELLO / "quantized_models" / Path(ONNX_MODEL_NAME).stem
    sys.argv = ["", "--model", str(openvino_model_path), "--val_dataset", str(val_dataset_path), "--output_dir", str(output_dir), "--model_name", TEST_MODELLO]
    quant_openvino.main()

    # Assert that the output directory and file were created
    assert output_dir.is_dir()
    assert (output_dir / "quantized_.xml").is_file()
