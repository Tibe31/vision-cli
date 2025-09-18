import sys
import yaml
import os
import json
import tempfile

# Import central paths
from config_paths import PATHS

def select_model_from_yaml(commessa):
    """
    Parses the ml_pipeline.yaml, presents an interactive selection menu,
    and writes selected model info to a temporary JSON file, printing its path to stdout.
    Prompts and errors are printed to stderr.
    """
    # Use central path configuration
    yaml_path = os.path.join(PATHS["data"], commessa, "ml_pipeline.yaml")
    
    if not os.path.exists(yaml_path):
        sys.stderr.write(f"ERRORE: File ml_pipeline.yaml non trovato per la commessa '{commessa}'.\n")
        return

    try:
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)

        models = config.get('models', [])
        if not models:
            sys.stderr.write(f"Nessun modello trovato nel file ml_pipeline.yaml per la commessa '{commessa}'.\n")
            return

        # --- Interactive Selection ---
        selected_model = None
        if len(models) == 1:
            selected_model = models[0]
            print(f"Trovato un singolo modello, selezionato automaticamente: {selected_model.get('model', 'N/A')}", file=sys.stderr)
        else:
            separator = "=" * 47
            print(separator, file=sys.stderr)
            print("Modelli disponibili. Scegli quale testare:", file=sys.stderr)
            print(separator, file=sys.stderr)
            for i, model_config in enumerate(models):
                model_name = model_config.get('model', 'N/A')
                model_type = model_config.get('type', 'N/A')
                print(f"  [{i+1}] {model_name} - [{model_type}]", file=sys.stderr)
            print(separator, file=sys.stderr)
            
            while True:
                try:
                    sys.stderr.write(f"Inserisci il numero (1-{len(models)}) o premi Invio per annullare: ")
                    sys.stderr.flush()
                    choice_str = sys.stdin.readline().strip()
                    if not choice_str:
                        print("\nSelezione annullata.")
                        return None
                    choice = int(choice_str)
                    if 1 <= choice <= len(models):
                        selected_model = models[choice - 1]
                        break
                    else:
                        print(f"Numero non valido. Inserisci un numero tra 1 e {len(models)}.", file=sys.stderr)
                except (ValueError, IndexError):
                    print("Input non valido. Inserisci un numero.", file=sys.stderr)
                except (KeyboardInterrupt, EOFError):
                    print("\nSelezione annullata.")
                    return None

        if selected_model:
            # Output batch-compatible environment assignments to stdout
            print(f'set "modello={selected_model.get("model", "")}"')
            print(f'set "model_type={selected_model.get("type", "")}"')
            print(f'set "model_env={selected_model.get("env", "")}"')

    except (IOError, yaml.YAMLError) as e:
        sys.stderr.write(f"ERRORE: Impossibile leggere o parsare il file ml_pipeline.yaml: {e}\n")

if __name__ == "__main__":
    if len(sys.argv) == 2:
        commessa_arg = sys.argv[1]
        select_model_from_yaml(commessa_arg)
    else:
        sys.exit(1)
