import argparse
import glob
import os
import sys
from pathlib import Path

import yaml

# Assicura che la directory degli script sia nel sys.path per importare config_paths
scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import PATHS
from object_detection_rfdetr.variants import COMPACT_ONNX_SUFFIX


def eprint(*args, **kwargs):
    """Stampa messaggi di interazione con l'utente su stderr."""
    print(*args, file=sys.stderr, **kwargs)
    sys.stderr.flush()

def get_model_type_from_config(commessa, modello_name):
    """Legge ml_pipeline.yaml, trova il modello per nome e restituisce il suo tipo."""
    config_path = Path(PATHS["data"]) / commessa / "ml_pipeline.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"ml_pipeline.yaml not found for project {commessa} at {config_path}")
    with open(config_path) as f:
        full_config = yaml.safe_load(f)
    models_list = full_config.get('models', [])
    for model_entry in models_list:
        if model_entry.get('model') == modello_name:
            return model_entry.get('type')
    raise ValueError(f"No configuration found for model '{modello_name}' in {config_path}")

def select_item_from_list(items, item_type="elemento"):
    """Mostra una lista di item su stderr e chiede all'utente di sceglierne uno."""
    if not items:
        return None
    separator = "=" * 47
    eprint(f"\n{separator}")
    eprint(f"Choose a {item_type} to export:")
    eprint(f"{separator}")
    for i, item in enumerate(items):
        name = Path(item).name
        eprint(f"  {i + 1}. {name}")
    eprint(f"{separator}")
    while True:
        try:
            eprint(f"Enter the number (1-{len(items)}) or press Enter to cancel: ", end='')
            choice_str = input()
            print()
            if not choice_str:
                return None
            choice = int(choice_str)
            if 1 <= choice <= len(items):
                return items[choice - 1]
            else:
                eprint("Invalid choice. Try again.")
        except ValueError:
            eprint("Invalid input. Enter a number.")
        except (KeyboardInterrupt, EOFError):
            eprint("\nSelection cancelled.")
            return None

def convert_to_openvino(onnx_file_path):
    eprint(f"Converting ONNX model: {Path(onnx_file_path).name}")
    # Crea la cartella di output per i modelli OpenVINO
    output_dir = Path(onnx_file_path).parent.parent / "openvino_models" / Path(onnx_file_path).stem
    output_dir.mkdir(parents=True, exist_ok=True)

    output_model_path = output_dir / f"{Path(onnx_file_path).stem}.xml"

    # Convert via the OpenVINO Python API. The former `mo` CLI is deprecated and
    # removed in recent OpenVINO releases (hence the "file not found" error), and
    # relying on a CLI on PATH was fragile. `save_model` writes an fp16-compressed
    # IR (.xml + .bin), matching `mo`'s default.
    try:
        import openvino as ov
        eprint("Converting via the OpenVINO API (openvino.convert_model)...")
        ov.save_model(ov.convert_model(str(onnx_file_path)), str(output_model_path))
        eprint(f"\nOpenVINO conversion complete. Model saved to: {output_dir}")
        return str(output_model_path)
    except Exception as e:  # noqa: BLE001 — surface any conversion failure
        eprint("--- ERROR during OpenVINO conversion ---")
        eprint(f"Error: {type(e).__name__}: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Esporta un modello in formato OpenVINO.")
    parser.add_argument("commessa", help="Numero della commessa (es. 1230)")
    parser.add_argument("modello", nargs='?', help="Nome del modello (opzionale)")
    parser.add_argument("--stage", choices=['select_modello', 'select_and_export_openvino'], required=True)
    args = parser.parse_args()

    try:
        if args.stage == 'select_modello':
            artifacts_commessa_path = Path(PATHS["artifacts"]) / args.commessa
            if not artifacts_commessa_path.exists():
                eprint(f"ERROR: The artifacts folder for project '{args.commessa}' does not exist.")
                sys.exit(1)
            modelli_in_artifacts = sorted([d.name for d in artifacts_commessa_path.iterdir() if d.is_dir()])
            if not modelli_in_artifacts:
                eprint(f"ERROR: No model found in the artifacts folder for project '{args.commessa}'.")
                sys.exit(1)
            selected_modello = select_item_from_list(modelli_in_artifacts, "modello")
            if not selected_modello:
                sys.exit(0)
            # For OpenVINO export, we don't need the model type, just the selected project
            print(f"{selected_modello}")

        elif args.stage == 'select_and_export_openvino':
            commessa, modello = args.commessa, args.modello
            if not modello:
                eprint("ERROR: The model name is required for this stage.")
                sys.exit(1)

            onnx_models_path = Path(PATHS["artifacts"]) / commessa / modello / "onnx_models"
            if not onnx_models_path.exists():
                raise FileNotFoundError(f"The 'onnx_models' folder does not exist in: {onnx_models_path}")

            eprint(f"\nLooking for ONNX models in: {onnx_models_path}")
            candidates = glob.glob(str(onnx_models_path / "**/*.onnx"), recursive=True)
            item_list = sorted(
                (path for path in candidates if not path.lower().endswith(COMPACT_ONNX_SUFFIX)),
                key=os.path.getctime, reverse=True,
            )
            item_type_str = "model (.onnx)"

            if not item_list:
                raise FileNotFoundError(f"No ONNX model eligible for OpenVINO conversion found in {onnx_models_path}")

            selected_item = select_item_from_list(item_list, item_type_str)
            if not selected_item:
                sys.exit(0)

            openvino_model_path = convert_to_openvino(selected_item)
            if openvino_model_path:
                onnx_model_name = Path(selected_item).stem
                print(f"{openvino_model_path};{onnx_model_name}")

    except (FileNotFoundError, ValueError) as e:
        eprint(f"ERROR: {e}")
        sys.exit(1)
    except (KeyboardInterrupt, EOFError):
        eprint("\nOperation cancelled by the user.")
        sys.exit(0)

if __name__ == "__main__":
    main()
