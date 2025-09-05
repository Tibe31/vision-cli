import sys
import yaml
import os

# Import the centralized paths
from config_paths import PATHS

def update_config_paths(commessa, modello, model_type):
    """
    Aggiorna il file config.yaml per un dato progetto.
    """
    # Use the centralized data root path
    data_root = PATHS.get("data")
    if not data_root:
        sys.stderr.write("ERRORE: Impossibile trovare 'data_root' in config_paths.py\n")
        sys.exit(1)

    config_dir = os.path.join(data_root, commessa, modello)
    config_path = os.path.join(config_dir, 'config.yaml')

    if not os.path.exists(config_path):
        sys.stderr.write(f"ERRORE: File di configurazione non trovato: {config_path}\n")
        sys.exit(1)

    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        if config is None:
            config = {}

        if model_type == 'classification':
            autosplit_enabled = config.get('auto_split', {}).get('enabled', False)
            if autosplit_enabled:
                # For autosplit, use paths relative to the project root
                config_dir_from_root = os.path.relpath(config_dir, PATHS["ai_projects_root"])
                if 'auto_split' not in config:
                    config['auto_split'] = {}
                config['auto_split']['source_dir'] = os.path.join(config_dir_from_root, 'dataset').replace("\\", "/")
                config['auto_split']['output_dir'] = os.path.join(config_dir_from_root, 'tmp_split').replace("\\", "/")
                print("Rilevato 'autosplit: enabled'. source_dir e output_dir impostati a percorso relativo.", file=sys.stderr)
            else:
                config['train_dir'] = 'train'
                config['val_dir'] = 'val'

        elif model_type == 'segmentation':
            config['train_dir'] = 'train'
            config['val_dir'] = 'val'

        elif model_type == 'object_detection':
            config['train'] = 'train'
            config['val'] = 'val'

        elif model_type == 'anomaly_detection':
            if 'dataset' not in config or not isinstance(config.get('dataset'), dict):
                config['dataset'] = {}
            config['dataset']['normal_dir'] = 'train'
            config['dataset']['normal_test_dir'] = 'test'
            config['dataset']['abnormal_dir'] = 'abnormal'

        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        
        print(f"Percorsi aggiornati con successo in {config_path}.", file=sys.stderr)

    except (IOError, yaml.YAMLError) as e:
        sys.stderr.write(f"ERRORE: Impossibile leggere o scrivere il file config.yaml: {e}\n")
        sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.stderr.write("Usage: python configure_paths.py <commessa> <modello> <model_type>\n")
        sys.exit(1)
    
    commessa_arg = sys.argv[1]
    modello_arg = sys.argv[2]
    model_type_arg = sys.argv[3]
    
    update_config_paths(commessa_arg, modello_arg, model_type_arg)