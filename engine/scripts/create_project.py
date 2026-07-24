import os
import sys
from datetime import date
from pathlib import Path

import yaml

# Ensure scripts directory is in sys.path to allow central config import
scripts_dir = os.path.abspath(os.path.dirname(__file__))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import PATHS

ALGORITHMS = ["classification", "object_detection", "object_detection_rfdetr", "segmentation", "yolo_segmentation", "rfdetr_segmentation", "anomaly_detection"]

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

def scaffold_project(commessa, modello, model_type, num_classes=None, class_names=None):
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
    logs.append("\n[INFO] Creazione albero cartelle...")
    try:
        dataset_path = modello_data_path / "dataset"
        os.makedirs(dataset_path, exist_ok=True)
        os.makedirs(modello_data_path / "onnx_models", exist_ok=True)
        os.makedirs(modello_artifacts_path / "models", exist_ok=True)
        os.makedirs(modello_artifacts_path / "onnx_models", exist_ok=True)
        os.makedirs(modello_artifacts_path / "logs", exist_ok=True)
        os.makedirs(modello_artifacts_path / "test_folder", exist_ok=True)

        if model_type.lower() in ('object_detection', 'object_detection_rfdetr', 'yolo_segmentation', 'rfdetr_segmentation'):
            os.makedirs(dataset_path / "images", exist_ok=True)
            os.makedirs(dataset_path / "labels", exist_ok=True)
            logs.append(f"[OK]   Cartelle 'images' e 'labels' create per {model_type}.")
        elif model_type.lower() == 'segmentation':
            os.makedirs(dataset_path / "images", exist_ok=True)
            os.makedirs(dataset_path / "masks", exist_ok=True)
            logs.append("[OK]   Cartelle 'images' e 'masks' create per segmentation.")

        logs.append("[OK]   Cartelle create con successo.")
    except OSError as e:
        logs.append(f"[ERRORE] Impossibile creare le cartelle: {e}")
        return logs

    # Handle config.yaml
    logs.append(f"[INFO] Gestione di config.yaml per '{model_type}'...")
    template_config_path = templates_path / model_type / "config.yaml"
    new_config_path = modello_data_path / "config.yaml"
    if template_config_path.exists():
        with open(template_config_path) as f:
            config_content = f.read()
        for placeholder, value in substitutions.items():
            config_content = config_content.replace(placeholder, value)
        with open(new_config_path, 'w') as f:
            f.write(config_content)
        logs.append("[OK]   config.yaml creato e personalizzato dal template.")

        # Se il tipo di modello è 'classification' e sono stati forniti i dettagli delle classi
        if model_type.lower() == 'classification' and num_classes is not None and class_names is not None:
            try:
                with open(new_config_path) as f:
                    config_data = yaml.safe_load(f)

                if 'model' not in config_data or not isinstance(config_data.get('model'), dict):
                    config_data['model'] = {}

                config_data['model']['num_classes'] = num_classes
                config_data['model']['class_names'] = class_names

                with open(new_config_path, 'w') as f:
                    yaml.dump(config_data, f, default_flow_style=False, sort_keys=False)

                for i in range(0, num_classes):
                    os.makedirs(modello_data_path / "dataset" / class_names[i], exist_ok=True)
                    logs.append(f"[OK] Creata cartella per la classe {class_names[i]}.")

                logs.append(f"[OK] config.yaml aggiornato con {num_classes} classi e i loro nomi.")
            except Exception as e:
                logs.append(f"[ERRORE] Impossibile aggiornare config.yaml: {e}")

    else:
        with open(new_config_path, 'w') as f:
            f.write(f"# ATTENZIONE: Nessun template trovato in templates/{model_type}/, compilare manualmente!\n")
        logs.append("[WARN] Nessun template trovato. Creato un config.yaml vuoto.")

    # Handle ml_pipeline.yaml
    logs.append("[INFO] Gestione di ml_pipeline.yaml...")
    dest_ml_pipeline_path = commessa_data_path / "ml_pipeline.yaml"
    template_ml_path = templates_path / "ml_pipeline.yaml"
    if not template_ml_path.exists():
        logs.append(f"[ERRORE] Template master non trovato: {template_ml_path}.")
        return logs

    with open(template_ml_path) as f:
        template_data = yaml.safe_load(f)

    model_blueprint = next((bp.copy() for bp in template_data.get('models', []) if bp.get('type') == model_type), None)
    if not model_blueprint:
        logs.append(f"[ERRORE] Impossibile trovare un modello di tipo '{model_type}' nel template.")
        return logs

    new_model_entry = substitute_placeholders(model_blueprint, substitutions)

    if not dest_ml_pipeline_path.exists():
        logs.append("[INFO] Commessa nuova. Creo ml_pipeline.yaml dal template.")
        processed_template = substitute_placeholders(template_data, substitutions)
        new_pipeline_data = {k: v for k, v in processed_template.items() if k != 'models'}
        new_pipeline_data['models'] = [new_model_entry]
        with open(dest_ml_pipeline_path, 'w') as f:
            yaml.dump(new_pipeline_data, f, default_flow_style=False, sort_keys=False)
        logs.append("[OK] Nuovo file ml_pipeline.yaml creato.")
    else:
        logs.append("[INFO] Commessa esistente. Aggiorno ml_pipeline.yaml...")
        with open(dest_ml_pipeline_path) as f:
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

def remove_model_entry(commessa, modello):
    """Remove a model's entry from the commessa's ml_pipeline.yaml.

    Returns (removed_count, remaining_count). ``removed_count`` is 0 when the
    file is missing or the model is not listed; ``remaining_count`` is how many
    models are still registered after the removal.
    """
    ml_path = Path(PATHS["data"]) / commessa / "ml_pipeline.yaml"
    if not ml_path.exists():
        return 0, 0
    try:
        data = yaml.safe_load(ml_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return 0, 0
    models = data.get("models") or []
    kept = [m for m in models if m.get("model") != modello]
    removed = len(models) - len(kept)
    if removed:
        data["models"] = kept
        with open(ml_path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    return removed, len(kept)

def handle_new_classification_project(model_type):
    num_classes = None
    class_names = None
    if model_type.lower() == 'classification':
        while True:
            try:
                num_classes_str = input("Quante classi vuoi analizzare? (es. 2, 3, ...): ")
                num_classes = int(num_classes_str)
                if num_classes > 1:
                    break
                else:
                    print("[ERRORE] Inserisci un numero maggiore di 1.")
            except ValueError:
                print("[ERRORE] Inserisci un numero intero valido.")

        class_names = []
        for i in range(num_classes):
            while True:
                name = input(f"Inserisci il nome per la classe {i + 1}: ")
                if name.strip():
                    class_names.append(name.strip())
                    break
                else:
                    print("[ERRORE] Il nome della classe non può essere vuoto.")
        return num_classes, class_names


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

        num_classes, class_names = None, None
        if model_type == "classification":
            num_classes, class_names = handle_new_classification_project(model_type)

        logs = scaffold_project(commessa, modello, model_type, num_classes=num_classes, class_names=class_names)
        for log_line in logs:
            print(log_line)
    except (ValueError, IndexError):
        print("\n[ERRORE] Scelta non valida.")
    except KeyboardInterrupt:
        print("\nOperazione annullata.")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        # Modalità interattiva se non vengono forniti argomenti
        interactive_cli_handler()
    elif len(sys.argv) == 4:
        # Modalità con argomenti da riga di comando
        commessa_arg = sys.argv[1]
        modello_arg = sys.argv[2]
        model_type_arg = sys.argv[3]

        if model_type_arg not in ALGORITHMS:
            print(f"[ERRORE] Tipo di modello non valido: {model_type_arg}", file=sys.stderr)
            print(f"Tipi validi: {ALGORITHMS}", file=sys.stderr)
            sys.exit(1)

        num_classes, class_names = None, None
        if model_type_arg == "classification":
            num_classes, class_names = handle_new_classification_project(model_type_arg)
        logs = scaffold_project(commessa_arg, modello_arg, model_type_arg, num_classes=num_classes, class_names=class_names)
        for log_line in logs:
            print(log_line)
    else:
        print("[ERRORE] Usage: python create_project.py [commessa modello model_type]", file=sys.stderr)
        print("Esegui senza argomenti per la modalità interattiva.", file=sys.stderr)
        sys.exit(1)
