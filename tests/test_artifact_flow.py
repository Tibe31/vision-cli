import os
import sys
import shutil
import subprocess
import importlib
import stat
from pathlib import Path
import pytest

# --- SETUP PERCORSI E IMPORT --- #
# Percorso radice del repository 'logos-engine', non dell'intero progetto
AI_ENGINE_ROOT = Path(__file__).parent.parent
SCRIPTS_PATH = AI_ENGINE_ROOT / "scripts"
MOCKS_PATH = AI_ENGINE_ROOT / "tests" / "mocks"
sys.path.insert(0, str(SCRIPTS_PATH))

# Importa i moduli che verranno usati
import create_project
import config_paths

# --- CONFIGURAZIONE DEI TEST --- #
TEST_COMMESSA = "9999"
TEST_MODELLO = "test_model"
TEST_ALGO_TYPE = "object_detection"


# --- FIXTURES DI PYTEST (APPROCCIO SICURO) --- #

@pytest.fixture
def safe_test_env(tmp_path_factory, monkeypatch):
    """Create a fully isolated test environment using temporary directories.

    Patches ``config_paths.PATHS`` in-memory so that no real filesystem
    locations are touched.  Mock receipt files (.success) are written inside
    the pytest-managed ``tmp_path_factory`` directory and cleaned up
    automatically — the real project root is never modified.
    """
    print("\n--- [SETUP] Creazione ambiente di test isolato... ---")

    tmp_project_root = tmp_path_factory.mktemp("ai_project_root")
    tmp_ai_data = tmp_project_root / "arche-data"
    tmp_ai_engine = tmp_project_root / "logos-engine"
    # Dedicated directory for mock receipt files — isolated from the real repo.
    tmp_receipts_dir = tmp_project_root / "receipts"
    tmp_receipts_dir.mkdir(parents=True, exist_ok=True)

    templates_path = tmp_ai_data / "templates"
    algo_template_path = templates_path / TEST_ALGO_TYPE
    dvc_path = tmp_ai_data / ".dvc"
    os.makedirs(algo_template_path, exist_ok=True)
    os.makedirs(dvc_path, exist_ok=True)

    mock_ml_pipeline_content = f"""
project_name: __commessa__
models:
  - model: __modello__
    type: {TEST_ALGO_TYPE}
    creation_date: __datetime__
"""
    (templates_path / "ml_pipeline.yaml").write_text(mock_ml_pipeline_content)
    (algo_template_path / "config.yaml").write_text("train_dir: dataset")
    mock_dvc_config_content = """
['core']
    remote = 'storage'
['remote "storage"']
    url = '/tmp/dvc-storage'
"""
    (dvc_path / "config").write_text(mock_dvc_config_content)

    subprocess.run(["git", "init"], cwd=tmp_ai_data, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=tmp_ai_data, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_ai_data, check=True)

    monkeypatch.setitem(config_paths.PATHS, "ai_projects_root", str(tmp_project_root))
    monkeypatch.setitem(config_paths.PATHS, "ai_engine_root", str(tmp_ai_engine))
    monkeypatch.setitem(config_paths.PATHS, "ai_data_root", str(tmp_ai_data))
    monkeypatch.setitem(config_paths.PATHS, "data", str(tmp_ai_data / "data"))
    monkeypatch.setitem(config_paths.PATHS, "artifacts", str(tmp_ai_data / "artifacts"))
    monkeypatch.setitem(config_paths.PATHS, "templates", str(templates_path))
    monkeypatch.setitem(config_paths.PATHS, "object_detection_train", str(MOCKS_PATH / 'mock_train.py'))
    monkeypatch.setitem(config_paths.PATHS, "object_detection_test", str(MOCKS_PATH / 'mock_test.py'))
    monkeypatch.setitem(config_paths.PATHS, "export_model", str(MOCKS_PATH / 'mock_export.py'))

    print("--- [SETUP] Ambiente isolato pronto. ---")

    # Expose both the data root and the receipts directory to the tests.
    yield tmp_ai_data, tmp_receipts_dir

    # tmp_project_root (and everything inside it) is cleaned up automatically
    # by pytest's tmp_path_factory — no manual teardown required.
    print("\n--- [TEARDOWN] Automatico via tmp_path_factory. ---")


@pytest.fixture
def created_project(safe_test_env):
    """Create a test project using the isolated environment fixture."""
    tmp_ai_data, tmp_receipts_dir = safe_test_env
    print("--- [FIXTURE] Creazione progetto di test... ---")
    create_project.scaffold_project(TEST_COMMESSA, TEST_MODELLO, TEST_ALGO_TYPE)
    print("--- [FIXTURE] Progetto creato. ---")
    return TEST_COMMESSA, TEST_MODELLO, tmp_ai_data, tmp_receipts_dir


# --- TEST SUITE (ORA SICURA) --- #

def test_project_creation(created_project):
    """Verify project scaffold creates the expected directory structure."""
    print("\n--- TEST: Verifica creazione progetto ---")
    commessa, modello, tmp_ai_data, _ = created_project
    data_path = tmp_ai_data / "data" / commessa
    assert (data_path / modello).is_dir()
    assert (data_path / "ml_pipeline.yaml").is_file()
    assert (data_path / modello / "config.yaml").is_file()
    print("--- PASSATO ---")


def test_dvc_add_flow(created_project):
    """Verify dvc_add_safe.py runs successfully on a freshly created project."""
    print("\n--- TEST: Verifica flusso DVC Add ---")
    commessa, _, tmp_ai_data, _ = created_project
    dvc_script = SCRIPTS_PATH / "dvc_add_safe.py"
    data_folder_to_add = tmp_ai_data / "data" / commessa

    process = subprocess.run(
        ["python", str(dvc_script), str(data_folder_to_add)],
        cwd=tmp_ai_data, capture_output=True, text=True,
    )
    assert process.returncode == 0, f"dvc_add_safe.py fallito: {process.stderr}"
    assert "[INFO] .gitignore gestito in modo sicuro." in process.stdout
    print("--- PASSATO ---")


def test_mocked_train_flow(created_project):
    """Verify the training pipeline using a mock script (no real ML)."""
    print("\n--- TEST: Verifica flusso di Training (Mock) ---")
    commessa, modello, _, tmp_receipts_dir = created_project
    train_script = config_paths.PATHS["object_detection_train"]

    train_proc = subprocess.run(
        ["python", train_script, commessa, modello],
        capture_output=True, text=True,
        env={**os.environ, "PROJECT_ROOT": str(tmp_receipts_dir)},
    )

    assert train_proc.returncode == 0, f"train_proc fallito: {train_proc.stderr}"
    assert (tmp_receipts_dir / "mock_train.success").exists()
    print("--- PASSATO ---")


def test_mocked_test_flow(created_project):
    """Verify the inference pipeline using a mock script."""
    print("\n--- TEST: Verifica flusso di Testing (Mock) ---")
    commessa, modello, _, tmp_receipts_dir = created_project
    test_script = config_paths.PATHS["object_detection_test"]

    test_proc = subprocess.run(
        ["python", test_script, commessa, modello, "dummy_path1", "dummy_path2", "dummy_path3"],
        capture_output=True, text=True,
        env={**os.environ, "PROJECT_ROOT": str(tmp_receipts_dir)},
    )

    assert test_proc.returncode == 0, f"Lo script mock di test ha fallito: {test_proc.stderr}"
    assert (tmp_receipts_dir / "mock_test.success").exists()
    print("--- PASSATO ---")


def test_mocked_export_flow(created_project):
    """Verify the export pipeline using a mock script."""
    print("\n--- TEST: Verifica flusso di Esportazione (Mock) ---")
    commessa, modello, _, tmp_receipts_dir = created_project
    export_script = config_paths.PATHS["export_model"]

    select_proc = subprocess.run(
        ["python", export_script, commessa, "--stage", "select_modello"],
        capture_output=True, text=True,
        env={**os.environ, "PROJECT_ROOT": str(tmp_receipts_dir)},
    )
    assert select_proc.returncode == 0
    assert select_proc.stdout.strip() == f"{modello} {TEST_ALGO_TYPE}"

    export_proc = subprocess.run(
        ["python", export_script, commessa, modello, "--stage", "select_and_export"],
        capture_output=True, text=True,
        env={**os.environ, "PROJECT_ROOT": str(tmp_receipts_dir)},
    )
    assert export_proc.returncode == 0
    assert (tmp_receipts_dir / "mock_export.success").exists()
    print("--- PASSATO ---")