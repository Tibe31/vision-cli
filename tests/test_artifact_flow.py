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
    """
    Fixture principale e sicura che crea un ambiente di test completamente isolato.
    Usa le fixture tmp_path_factory e monkeypatch di pytest per evitare di
    toccare qualsiasi file reale del progetto.
    """
    print("\n--- [SETUP] Creazione ambiente di test isolato... ---")
    
    # 1. Crea una cartella radice temporanea per l'intero progetto mock
    tmp_project_root = tmp_path_factory.mktemp("ai_project_root")
    tmp_ai_data = tmp_project_root / "arche-data"
    tmp_ai_engine = tmp_project_root / "logos-engine"

    # 2. Crea la struttura di cartelle mockata necessaria
    templates_path = tmp_ai_data / "templates"
    algo_template_path = templates_path / TEST_ALGO_TYPE
    dvc_path = tmp_ai_data / ".dvc"
    os.makedirs(algo_template_path, exist_ok=True)
    os.makedirs(dvc_path, exist_ok=True)

    # 3. Crea i file template e di configurazione fittizi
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

    # 4. Inizializza un repository Git fittizio per DVC
    subprocess.run(["git", "init"], cwd=tmp_ai_data, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=tmp_ai_data, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_ai_data, check=True)

    # 5. Monkeypatch: intercetta le chiamate a config_paths.PATHS in memoria
    # e le reindirizza alle nostre cartelle temporanee.
    monkeypatch.setitem(config_paths.PATHS, "ai_projects_root", str(tmp_project_root))
    monkeypatch.setitem(config_paths.PATHS, "ai_engine_root", str(tmp_ai_engine))
    monkeypatch.setitem(config_paths.PATHS, "ai_data_root", str(tmp_ai_data))
    monkeypatch.setitem(config_paths.PATHS, "data", str(tmp_ai_data / "data"))
    monkeypatch.setitem(config_paths.PATHS, "artifacts", str(tmp_ai_data / "artifacts"))
    monkeypatch.setitem(config_paths.PATHS, "templates", str(templates_path))
    
    # Reindirizza anche gli script di training/test ai mock reali
    monkeypatch.setitem(config_paths.PATHS, "object_detection_train", str(MOCKS_PATH / 'mock_train.py'))
    monkeypatch.setitem(config_paths.PATHS, "object_detection_test", str(MOCKS_PATH / 'mock_test.py'))
    monkeypatch.setitem(config_paths.PATHS, "export_model", str(MOCKS_PATH / 'mock_export.py'))

    # Pulisce i file .success da esecuzioni precedenti
    for mock_receipt in ["mock_train.success", "mock_test.success", "mock_export.success"]:
        receipt_path = AI_ENGINE_ROOT.parent / mock_receipt
        if receipt_path.exists():
            os.remove(receipt_path)
            
    print("--- [SETUP] Ambiente isolato pronto. ---")

    yield tmp_ai_data # Rende disponibile il path temporaneo ai test, se necessario

    # --- TEARDOWN ---
    # Pytest gestisce automaticamente la pulizia di tmp_project_root.
    # Dobbiamo solo pulire i file .success creati fuori dalla cartella temporanea.
    print("\n--- [TEARDOWN] Pulizia file .success... ---")
    for mock_receipt in ["mock_train.success", "mock_test.success", "mock_export.success"]:
        # I mock script creano questi file nella root del progetto (AI_projects)
        receipt_path = AI_ENGINE_ROOT.parent / mock_receipt
        if receipt_path.exists():
            os.remove(receipt_path)
    print("--- [TEARDOWN] Pulizia completata. ---")


@pytest.fixture
def created_project(safe_test_env):
    """Fixture che crea un progetto di test usando l'ambiente sicuro."""
    print("--- [FIXTURE] Creazione progetto di test... ---")
    create_project.scaffold_project(TEST_COMMESSA, TEST_MODELLO, TEST_ALGO_TYPE)
    print("--- [FIXTURE] Progetto creato. ---")
    # Ritorna i dati necessari ai test, incluso il path temporaneo di arche-data
    return TEST_COMMESSA, TEST_MODELLO, safe_test_env


# --- TEST SUITE (ORA SICURA) --- #

def test_project_creation(created_project):
    """Verifica che la creazione del progetto abbia generato i file corretti."""
    print("\n--- TEST: Verifica creazione progetto ---")
    commessa, modello, temp_ai_data_path = created_project
    data_path = temp_ai_data_path / "data" / commessa
    assert (data_path / modello).is_dir()
    assert (data_path / "ml_pipeline.yaml").is_file()
    assert (data_path / modello / "config.yaml").is_file()
    print("--- PASSATO ---")

def test_dvc_add_flow(created_project):
    """Testa l'esecuzione di dvc_add_safe.py sul progetto creato."""
    print("\n--- TEST: Verifica flusso DVC Add ---")
    commessa, _, temp_ai_data_path = created_project
    dvc_script = SCRIPTS_PATH / "dvc_add_safe.py"
    data_folder_to_add = temp_ai_data_path / "data" / commessa
    
    # DVC deve essere eseguito dalla cartella che contiene .dvc (la nostra temp_ai_data_path)
    process = subprocess.run(
        ["python", str(dvc_script), str(data_folder_to_add)], 
        cwd=temp_ai_data_path, capture_output=True, text=True
    )
    assert process.returncode == 0, f"dvc_add_safe.py fallito: {process.stderr}"
    assert "[INFO] .gitignore gestito in modo sicuro." in process.stdout
    print("--- PASSATO ---")

def test_mocked_train_flow(created_project):
    """Testa il flusso di training usando la configurazione mockata."""
    print("\n--- TEST: Verifica flusso di Training (Mock) ---")
    commessa, modello, _ = created_project
    train_script = config_paths.PATHS["object_detection_train"]
    
    # I mock script ora devono sapere dove si trova la root del progetto reale
    # per creare i file .success nel posto giusto.
    project_root_path = AI_ENGINE_ROOT.parent
    
    train_proc = subprocess.run(
        ["python", train_script, commessa, modello], 
        capture_output=True, text=True,
        env={**os.environ, "PROJECT_ROOT": str(project_root_path)}
    )
    
    assert train_proc.returncode == 0, f"train_proc fallito: {train_proc.stderr}"
    assert (project_root_path / "mock_train.success").exists()
    print("--- PASSATO ---")

def test_mocked_test_flow(created_project):
    """Testa il flusso di testing usando la configurazione mockata."""
    print("\n--- TEST: Verifica flusso di Testing (Mock) ---")
    commessa, modello, _ = created_project
    test_script = config_paths.PATHS["object_detection_test"]
    project_root_path = AI_ENGINE_ROOT.parent

    test_proc = subprocess.run(
        ["python", test_script, commessa, modello, "dummy_path1", "dummy_path2", "dummy_path3"],
        capture_output=True, text=True,
        env={**os.environ, "PROJECT_ROOT": str(project_root_path)}
    )
    
    assert test_proc.returncode == 0, f"Lo script mock di test ha fallito: {test_proc.stderr}"
    assert (project_root_path / "mock_test.success").exists()
    print("--- PASSATO ---")

def test_mocked_export_flow(created_project):
    """Testa il flusso di esportazione usando la configurazione mockata."""
    print("\n--- TEST: Verifica flusso di Esportazione (Mock) ---")
    commessa, modello, _ = created_project
    export_script = config_paths.PATHS["export_model"]
    project_root_path = AI_ENGINE_ROOT.parent

    # Simula la prima fase: selezione modello
    select_proc = subprocess.run(
        ["python", export_script, commessa, "--stage", "select_modello"],
        capture_output=True, text=True,
        env={**os.environ, "PROJECT_ROOT": str(project_root_path)}
    )
    assert select_proc.returncode == 0
    assert select_proc.stdout.strip() == f"{modello} {TEST_ALGO_TYPE}"

    # Simula la seconda fase: esportazione
    export_proc = subprocess.run(
        ["python", export_script, commessa, modello, "--stage", "select_and_export"],
        capture_output=True, text=True,
        env={**os.environ, "PROJECT_ROOT": str(project_root_path)}
    )
    assert export_proc.returncode == 0
    assert (project_root_path / "mock_export.success").exists()
    print("--- PASSATO ---")