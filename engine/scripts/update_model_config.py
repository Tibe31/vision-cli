import os
import sys

import yaml

# Import the centralized paths
from config_paths import PATHS


def update_config_paths(commessa, modello, model_type):
    """
    Aggiorna il file config.yaml per un dato progetto.
    """
    # Use the centralized data root path
    data_root = PATHS.get("data")
    if not data_root:
        sys.stderr.write("ERROR: Impossibile trovare 'data' in config_paths.py\n")
        sys.exit(1)

    config_dir = os.path.join(data_root, commessa, modello)
    config_path = os.path.join(config_dir, 'config.yaml')

    if not os.path.exists(config_path):
        sys.stderr.write(f"ERROR: Configuration file not found: {config_path}\n")
        sys.exit(1)

    try:
        with open(config_path) as f:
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
                print("Detected 'autosplit: enabled'. source_dir and output_dir set to a relative path.", file=sys.stderr)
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

        print(f"Paths updated successfully in {config_path}.", file=sys.stderr)

    except (OSError, yaml.YAMLError) as e:
        sys.stderr.write(f"ERROR: Impossibile leggere o scrivere il file config.yaml: {e}\n")
        sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.stderr.write("Usage: python update_model_config.py <commessa> <modello> <model_type>\n")
        sys.exit(1)

    commessa_arg = sys.argv[1]
    modello_arg = sys.argv[2]
    model_type_arg = sys.argv[3]

    update_config_paths(commessa_arg, modello_arg, model_type_arg)
