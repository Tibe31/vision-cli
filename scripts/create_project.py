import os
import sys
import yaml
import shutil
from pathlib import Path
from datetime import date

# Ensure scripts directory is in sys.path to allow central config import
scripts_dir = os.path.abspath(os.path.dirname(__file__))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import PATHS

ALGORITHMS = ["classification", "object_detection", "segmentation", "anomaly_detection"]

def substitute_placeholders(data, substitutions):
    """
    Sostituisce ricorsivamente i segnaposto in una struttura dati (dizionario o lista).
    """
    if isinstance(data, dict):
        return {k: substitute_placeholders(v, substitutions) for k, v in data.items()}
    elif isinstance(data, list):
        return [substitute_placeholders(i, substitutions) for i in data]
    elif isinstance(data, str):
        for placeholder, value in substitutions.items():
            data = data.replace(placeholder, str(value))
        return data
    else:
        return data

def scaffold_project(commessa, modello, model_type):
    """Funzione logica per creare la struttura del progetto. Ritorna una lista di log."""
    logs = []
    substitutions = {
        '__commessa__': commessa,
        '__modello__': modello,
        '__datetime__': date.today().strftime('%Y-%m-%d')
    }

    # Define Paths using central config
    data_path = Path(PATHS["data"])
    commessa_data_path = data_path / commessa
    modello_data_path = commessa_data_path / modello
    artifacts_path = Path(PATHS["artifacts"])
    modello_artifacts_path = artifacts_path / commessa / modello
    templates_path = Path(PATHS["templates"])

    # Create Directories
    logs.append("[INFO] Creazione albero cartelle...")
    try:
        os.makedirs(modello_data_path / "dataset", exist_ok=True)
        os.makedirs(modello_data_path / "onnx_models", exist_ok=True)
        os.makedirs(modello_artifacts_path / "models", exist_ok=True)
        os.makedirs(modello_artifacts_path / "onnx_models", exist_ok=True)
        os.makedirs(modello_artifacts_path / "logs", exist_ok=True)
        os.makedirs(modello_artifacts_path / "test_folder", exist_ok=True)
        logs.append("[OK]   Cartelle create con successo.")
    except OSError as e:
        logs.append(f"[ERRORE] Impossibile creare le cartelle: {e}")
        return logs

    # Handle config.yaml
    logs.append(f"[INFO] Gestione di config.yaml per '{model_type}'...")
    template_config_path = templates_path / model_type / "config.yaml"
    new_config_path = modello_data_path / "config.yaml"
    if template_config_path.exists():
        with open(template_config_path, 'r') as f:
            config_content = f.read()
        for placeholder, value in substitutions.items():
            config_content = config_content.replace(placeholder, value)
        with open(new_config_path, 'w') as f:
            f.write(config_content)
        logs.append(f"[OK]   config.yaml creato e personalizzato dal template.")
    else:
        with open(new_config_path, 'w') as f:
            f.write(f"# ATTENZIONE: Nessun template trovato in templates/{model_type}/, compilare manualmente!\n")
        logs.append(f"[WARN] Nessun template trovato. Creato un config.yaml vuoto.")

    # Handle ml_pipeline.yaml
    logs.append("[INFO] Gestione di ml_pipeline.yaml...")
    dest_ml_pipeline_path = commessa_data_path / "ml_pipeline.yaml"
    template_ml_path = templates_path / "ml_pipeline.yaml"
    if not template_ml_path.exists():
        logs.append(f"[ERRORE] Template master non trovato: {template_ml_path}.")
        return logs

    with open(template_ml_path, 'r') as f:
        template_data = yaml.safe_load(f)

    model_blueprint = next((bp.copy() for bp in template_data.get('models', []) if bp.get('type') == model_type), None)
    if not model_blueprint:
        logs.append(f"[ERRORE] Impossibile trovare un modello di tipo '{model_type}' nel template.")
        return logs

    new_model_entry = substitute_placeholders(model_blueprint, substitutions)

    if not dest_ml_pipeline_path.exists():
        logs.append(f"[INFO] Commessa nuova. Creo ml_pipeline.yaml dal template.")
        processed_template = substitute_placeholders(template_data, substitutions)
        new_pipeline_data = {k: v for k, v in processed_template.items() if k != 'models'}
        new_pipeline_data['models'] = [new_model_entry]
        with open(dest_ml_pipeline_path, 'w') as f:
            yaml.dump(new_pipeline_data, f, default_flow_style=False, sort_keys=False)
        logs.append(f"[OK] Nuovo file ml_pipeline.yaml creato.")
    else:
        logs.append("[INFO] Commessa esistente. Aggiorno ml_pipeline.yaml...")
        with open(dest_ml_pipeline_path, 'r') as f:
            try:
                pipeline_data = yaml.safe_load(f)
                if 'models' not in pipeline_data or not isinstance(pipeline_data['models'], list):
                    pipeline_data['models'] = []
            except yaml.YAMLError:
                pipeline_data = {'project_name': commessa, 'models': []}
        if not any(entry.get('model') == modello for entry in pipeline_data.get('models', [])):
            pipeline_data['models'].append(new_model_entry)
            with open(dest_ml_pipeline_path, 'w') as f:
                yaml.dump(pipeline_data, f, default_flow_style=False, sort_keys=False)
            logs.append(f"[OK]   Modello '{modello}' aggiunto.")
        else:
            logs.append(f"[INFO] Il modello '{modello}' esiste gia. Nessuna modifica.")

    logs.append("\n--- Struttura Progetto Creata con Successo! ---")
    return logs

def interactive_cli_handler():
    """Gestisce l'interazione da riga di comando per la creazione del progetto."""
    print("--- Creazione Nuovo Progetto ---")
    try:
        commessa = input("Numero della nuova commessa: ")
        modello = input("Nome del nuovo modello: ")
        print("\nScegli il tipo di algoritmo:")
        for i, algo in enumerate(ALGORITHMS, 1):
            print(f"  {i}. {algo}")
        choice = input(f"Inserisci il numero (1-{len(ALGORITHMS)}): ")
        model_type = ALGORITHMS[int(choice) - 1]
        if not all([commessa.strip(), modello.strip(), model_type.strip()]):
             print("\n[ERRORE] Tutti i campi sono obbligatori.")
             return
        logs = scaffold_project(commessa, modello, model_type)
        for log_line in logs:
            print(log_line)
    except (ValueError, IndexError):
        print("\n[ERRORE] Scelta non valida.")
    except KeyboardInterrupt:
        print("\nOperazione annullata.")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("[ERRORE] Usage: python create_project.py <commessa> <modello> <model_type>", file=sys.stderr)
        sys.exit(1)

    commessa_arg = sys.argv[1]
    modello_arg = sys.argv[2]
    model_type_arg = sys.argv[3]

    if model_type_arg not in ALGORITHMS:
        print(f"[ERRORE] Tipo di modello non valido: {model_type_arg}", file=sys.stderr)
        print(f"Tipi validi: {ALGORITHMS}", file=sys.stderr)
        sys.exit(1)

    logs = scaffold_project(commessa_arg, modello_arg, model_type_arg)
    for log_line in logs:
        print(log_line)
