import os
import sys
import shutil
import subprocess
import importlib
from pathlib import Path
import pytest

# --- SETUP PERCORSI E IMPORT --- #
PROJECT_ROOT = Path(__file__).parent.parent.parent
SCRIPTS_PATH = PROJECT_ROOT / "ai-engine" / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH))

# Importa i moduli che verranno usati
import create_project
import config_paths

# --- CONFIGURAZIONE DEI TEST --- #
TEST_COMMESSA = "9999"
TEST_MODELLO = "test_model"
TEST_ALGO_TYPE = "object_detection"

# Percorsi
AI_DATA_PATH = PROJECT_ROOT / "ai-data"
TEST_DATA_PATH = AI_DATA_PATH / "data" / TEST_COMMESSA
TEST_ARTIFACTS_PATH = AI_DATA_PATH / "artifacts" / TEST_COMMESSA
CONFIG_PATHS_PY = SCRIPTS_PATH / "config_paths.py"
CONFIG_PATHS_BAK = SCRIPTS_PATH / "config_paths.py.bak"
MOCKS_PATH = PROJECT_ROOT / "ai-engine" / "tests" / "mocks"

# --- FIXTURES DI PYTEST --- #

@pytest.fixture(scope="module")
def test_environment():
    """Fixture principale che pulisce l'ambiente prima e dopo la sessione di test."""
    print("\n--- [SETUP] Pulizia ambiente di test... ---")
    if CONFIG_PATHS_BAK.exists():
        shutil.move(CONFIG_PATHS_BAK, CONFIG_PATHS_PY)
    for mock_receipt in ["mock_train.success", "mock_test.success", "mock_export.success"]:
        if (PROJECT_ROOT / mock_receipt).exists():
            os.remove(PROJECT_ROOT / mock_receipt)
    if TEST_DATA_PATH.exists(): shutil.rmtree(TEST_DATA_PATH)
    if TEST_ARTIFACTS_PATH.exists(): shutil.rmtree(TEST_ARTIFACTS_PATH)
    print("--- [SETUP] Ambiente pulito. ---")

    yield # Esecuzione dei test

    print("\n--- [TEARDOWN] Pulizia finale... ---")
    if CONFIG_PATHS_BAK.exists():
        shutil.move(CONFIG_PATHS_BAK, CONFIG_PATHS_PY)
    for mock_receipt in ["mock_train.success", "mock_test.success", "mock_export.success"]:
        if (PROJECT_ROOT / mock_receipt).exists():
            os.remove(PROJECT_ROOT / mock_receipt)
    if TEST_DATA_PATH.exists(): shutil.rmtree(TEST_DATA_PATH)
    if TEST_ARTIFACTS_PATH.exists(): shutil.rmtree(TEST_ARTIFACTS_PATH)
    print("--- [TEARDOWN] Pulizia completata. ---")

@pytest.fixture(scope="module")
def created_project(test_environment):
    """Fixture che crea un progetto di test e lo rende disponibile ai test."""
    print("--- [FIXTURE] Creazione progetto di test... ---")
    create_project.scaffold_project(TEST_COMMESSA, TEST_MODELLO, TEST_ALGO_TYPE)
    print("--- [FIXTURE] Progetto creato. ---")
    return TEST_COMMESSA, TEST_MODELLO

@pytest.fixture
def mock_enabled_config():
    """Fixture che attiva la modalità mock e la disattiva dopo il test."""
    print("  -- [MOCK] Abilitazione modalità mock... --")
    if CONFIG_PATHS_PY.exists():
        shutil.copy(CONFIG_PATHS_PY, CONFIG_PATHS_BAK)

    # Percorsi dinamici
    ai_projects_root_posix = PROJECT_ROOT.as_posix()
    ai_engine_root_posix = (PROJECT_ROOT / "ai-engine").as_posix()
    ai_data_root_posix = (PROJECT_ROOT / "ai-data").as_posix()
    scripts_dir_posix = (PROJECT_ROOT / "ai-engine" / "scripts").as_posix()
    mocks_path_posix = MOCKS_PATH.as_posix()

    mock_content = f"""# File di configurazione MOCK per i test
import os

# Percorsi radice dinamici
AI_PROJECTS_ROOT = '{ai_projects_root_posix}'
AI_ENGINE_ROOT = '{ai_engine_root_posix}'
AI_DATA_ROOT = '{ai_data_root_posix}'
SCRIPTS_DIR = '{scripts_dir_posix}'
MOCKS_DIR = '{mocks_path_posix}'

# Percorsi degli script mock
mock_train_path = os.path.join(MOCKS_DIR, 'mock_train.py')
mock_test_path = os.path.join(MOCKS_DIR, 'mock_test.py')
mock_export_path = os.path.join(MOCKS_DIR, 'mock_export.py')
mock_labelimg_path = os.path.join(MOCKS_DIR, 'mock_labelimg.py')
mock_mask_painter_path = os.path.join(MOCKS_DIR, 'mock_mask_painter.py')
mock_dvc_manager_path = os.path.join(MOCKS_DIR, 'mock_dvc_manager.py')

PATHS = {{
    # Percorsi radice
    "ai_projects_root": AI_PROJECTS_ROOT,
    "ai_engine_root": AI_ENGINE_ROOT,
    "ai_data_root": AI_DATA_ROOT,

    # Cartelle principali
    "scripts": SCRIPTS_DIR,
    "data": os.path.join(AI_DATA_ROOT, "data"),
    "artifacts": os.path.join(AI_DATA_ROOT, "artifacts"),
    "templates": os.path.join(AI_DATA_ROOT, "templates"),
    
    # Script reali (non mockati)
    "parse_yaml": os.path.join(SCRIPTS_DIR, "parse_yaml.py"),
    "update_model_config": os.path.join(SCRIPTS_DIR, "update_model_config.py"),

    # Script mockati per i test
    "export_model": mock_export_path,
    "classification_train": mock_train_path, "object_detection_train": mock_train_path,
    "segmentation_train": mock_train_path, "anomaly_detection_train": mock_train_path,
    "classification_test": mock_test_path, "object_detection_test": mock_test_path,
    "segmentation_test": mock_test_path, "anomaly_detection_test": mock_test_path,
    "labelimg": mock_labelimg_path,
    "mask_painter": mock_mask_painter_path,
    "dvc_manager": mock_dvc_manager_path,
}}
"""
    with open(CONFIG_PATHS_PY, "w") as f:
        f.write(mock_content)

    yield # Esecuzione del test che usa questa fixture

    print("  -- [MOCK] Disabilitazione modalità mock... --")
    if CONFIG_PATHS_BAK.exists():
        shutil.move(CONFIG_PATHS_BAK, CONFIG_PATHS_PY)

# --- TEST SUITE --- #

def test_project_creation(created_project):
    """Verifica che la creazione del progetto abbia generato i file corretti."""
    print("\n--- TEST: Verifica creazione progetto ---")
    commessa, modello = created_project
    data_path = AI_DATA_PATH / "data" / commessa
    assert (data_path / modello).is_dir()
    assert (data_path / "ml_pipeline.yaml").is_file()
    assert (data_path / modello / "config.yaml").is_file()
    print("--- PASSATO ---")

def test_dvc_add_flow(created_project):
    """Testa l'esecuzione di dvc_add_safe.py sul progetto creato."""
    print("\n--- TEST: Verifica flusso DVC Add ---")
    commessa, _ = created_project
    dvc_script = SCRIPTS_PATH / "dvc_add_safe.py"
    data_folder_to_add = AI_DATA_PATH / "data" / commessa
    
    # DVC deve essere eseguito dalla cartella che contiene .dvc
    process = subprocess.run(
        ["python", str(dvc_script), str(data_folder_to_add)], 
        cwd=AI_DATA_PATH, capture_output=True, text=True
    )
    assert process.returncode == 0, f"dvc_add_safe.py fallito: {process.stderr}"
    assert "[INFO] .gitignore gestito in modo sicuro." in process.stdout
    print("--- PASSATO ---")

def test_mocked_train_flow(created_project, mock_enabled_config):
    """Testa il flusso di training usando la configurazione mockata."""
    print("\n--- TEST: Verifica flusso di Training (Mock) ---")
    commessa, modello = created_project

    # Forziamo il ricaricamento del modulo config_paths per usare la versione mockata
    importlib.reload(config_paths)
    train_script = config_paths.PATHS["object_detection_train"]
    train_proc = subprocess.run(["python", train_script, commessa, modello], capture_output=True, text=True)
    
    assert train_proc.returncode == 0
    assert (PROJECT_ROOT / "mock_train.success").exists()
    os.remove(PROJECT_ROOT / "mock_train.success")
    print("--- PASSATO ---")

def test_mocked_test_flow(created_project, mock_enabled_config):
    """Testa il flusso di testing usando la configurazione mockata."""
    print("\n--- TEST: Verifica flusso di Testing (Mock) ---")
    commessa, modello = created_project

    importlib.reload(config_paths)
    test_script = config_paths.PATHS["object_detection_test"]
    
    # Lo script di test si aspetta 5 argomenti
    test_proc = subprocess.run(["python", test_script, commessa, modello, "dummy_path1", "dummy_path2", "dummy_path3"], capture_output=True, text=True)
    
    assert test_proc.returncode == 0, f"Lo script mock di test ha fallito: {test_proc.stderr}"
    assert (PROJECT_ROOT / "mock_test.success").exists()
    os.remove(PROJECT_ROOT / "mock_test.success")
    print("--- PASSATO ---")

def test_mocked_export_flow(created_project, mock_enabled_config):
    """Testa il flusso di esportazione usando la configurazione mockata."""
    print("\n--- TEST: Verifica flusso di Esportazione (Mock) ---")
    commessa, modello = created_project

    importlib.reload(config_paths)
    export_script = config_paths.PATHS["export_model"]

    # Simula la prima fase: selezione modello
    select_proc = subprocess.run(["python", export_script, commessa, "--stage", "select_modello"], capture_output=True, text=True)
    assert select_proc.returncode == 0
    assert select_proc.stdout.strip() == f"{modello} {TEST_ALGO_TYPE}"

    # Simula la seconda fase: esportazione
    export_proc = subprocess.run(["python", export_script, commessa, modello, "--stage", "select_and_export"], capture_output=True, text=True)
    assert export_proc.returncode == 0
    assert (PROJECT_ROOT / "mock_export.success").exists()
    os.remove(PROJECT_ROOT / "mock_export.success")
    print("--- PASSATO ---")


