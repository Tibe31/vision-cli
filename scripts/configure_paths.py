import sys
import yaml
import os

def update_config_paths(commessa, modello, model_type):
    """
    Aggiorna il file config.yaml per un dato progetto. I percorsi salvati sono relativi
    alla cartella 'dataset' che si trova allo stesso livello del file di config.
    """
    config_dir = os.path.join('ai-data', 'data', commessa, modello)
    config_path = os.path.join(config_dir, 'config.yaml')

    if not os.path.exists(config_path):
        sys.stderr.write(f"ERRORE: File di configurazione non trovato: {config_path}\n")
        sys.exit(1)

    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        if config is None:
            config = {}

        # Gli script di training assumono che la base sia la cartella 'dataset'.
        # Quindi, forniamo solo i nomi delle sottocartelle.

        if model_type == 'classification':
            autosplit_enabled = config.get('auto_split', {}).get('enabled', False)
            if autosplit_enabled:
                # Per l'autosplit, usiamo percorsi relativi alla root del progetto
                config_dir_from_root = os.path.join('ai-data', 'data', commessa, modello)
                if 'auto_split' not in config:
                    config['auto_split'] = {}
                config['auto_split']['source_dir'] = os.path.join(config_dir_from_root, 'dataset')
                config['auto_split']['output_dir'] = os.path.join(config_dir_from_root, 'tmp_split')
                print("Rilevato 'autosplit: enabled'. source_dir e output_dir impostati a percorso relativo.", file=sys.stderr)
            else:
                # Per il caso non-autosplit, i percorsi sono relativi alla cartella 'dataset'
                config['train_dir'] = 'train'
                config['val_dir'] = 'val'

        elif model_type == 'segmentation':
            config['train_dir'] = 'train'
            config['val_dir'] = 'val'

        elif model_type == 'object_detection':
            config['train'] = 'train'
            config['val'] = 'val'

        elif model_type == 'anomaly_detection':
            if 'path' not in config or not isinstance(config.get('path'), dict):
                config['path'] = {}
            config['path']['train'] = 'train'
            config['path']['test'] = 'test'
            config['path']['abnormal'] = 'abnormal'

        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        
        print("Percorsi aggiornati con successo.", file=sys.stderr)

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