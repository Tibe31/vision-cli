import sys
import yaml
import os

def parse_config(commessa, modello):
    """
    Parses the ml_pipeline.yaml file to find the type and env for a given model.
    """
    yaml_path = os.path.join("C:", os.sep, "AI_projects", "ai-data", "data", commessa, "ml_pipeline.yaml")
    
    try:
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        
        if not config or 'models' not in config:
            return

        for model_config in config.get('models', []):
            if model_config and model_config.get('model') == modello:
                model_type = model_config.get('type')
                model_env = model_config.get('env')
                
                if model_type and model_env:
                    print(f"{model_type} {model_env}")
                    return
    except (IOError, yaml.YAMLError):
        # Fail silently. The batch script will report the error.
        pass

def list_models(commessa):
    """
    Parses the ml_pipeline.yaml file and lists all models and their types.
    """
    yaml_path = os.path.join("C:", os.sep, "AI_projects", "ai-data", "data", commessa, "ml_pipeline.yaml")
    
    if not os.path.exists(yaml_path):
        print(f"ERRORE: File ml_pipeline.yaml non trovato per la commessa '{commessa}'.")
        return

    try:
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)

        if not config or 'models' not in config:
            print(f"Nessun modello trovato nel file ml_pipeline.yaml per la commessa '{commessa}'.")
            return
        
        print("Modelli disponibili:")
        for model_config in config.get('models', []):
            if model_config:
                model_name = model_config.get('model', 'N/A')
                model_type = model_config.get('type', 'N/A')
                print(f"  {model_name} - [{model_type}]")

    except (IOError, yaml.YAMLError) as e:
        print(f"ERRORE: Impossibile leggere o parsare il file ml_pipeline.yaml: {e}")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        commessa_arg = sys.argv[1]
        list_models(commessa_arg)
    elif len(sys.argv) == 3:
        commessa_arg = sys.argv[1]
        modello_arg = sys.argv[2]
        parse_config(commessa_arg, modello_arg)
    else:
        print("Usage: python parse_yaml.py <commessa> [<modello>]")
        sys.exit(1)
