import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

# Assicura che la directory degli script sia nel sys.path per importare config_paths
scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import PATHS


def eprint(*args, **kwargs):
    """Stampa messaggi di interazione con l'utente su stderr."""
    print(*args, file=sys.stderr, **kwargs)
    sys.stderr.flush()

def get_model_type_from_config(commessa, modello_name):
    """Legge ml_pipeline.yaml, trova il modello per nome e restituisce il suo tipo."""
    config_path = Path(PATHS["data"]) / commessa / "ml_pipeline.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"File ml_pipeline.yaml non trovato per la commessa {commessa} in {config_path}")
    with open(config_path) as f:
        full_config = yaml.safe_load(f)
    models_list = full_config.get('models', [])
    for model_entry in models_list:
        if model_entry.get('model') == modello_name:
            return model_entry.get('type')
    raise ValueError(f"Nessuna configurazione trovata per il modello '{modello_name}' in {config_path}")

def select_item_from_list(items, item_type="elemento", display_base=None):
    """Mostra una lista di item su stderr e chiede all'utente di sceglierne uno."""
    if not items:
        return None
    separator = "=" * 47
    eprint(f"\n{separator}")
    eprint(f"Scegli un {item_type} da esportare:")
    eprint(f"{separator}")
    for i, item in enumerate(items):
        if display_base:
            name = os.path.relpath(str(item), display_base)
        else:
            name = Path(item).name
        eprint(f"  {i + 1}. {name}")
    eprint(f"{separator}")
    while True:
        try:
            eprint(f"Inserisci il numero (1-{len(items)}) o premi Invio per annullare: ", end='')
            choice_str = input()
            print()
            if not choice_str:
                return None
            choice = int(choice_str)
            if 1 <= choice <= len(items):
                return items[choice - 1]
            else:
                eprint("Scelta non valida. Riprova.")
        except ValueError:
            eprint("Input non valido. Inserisci un numero.")
        except (KeyboardInterrupt, EOFError):
            eprint("\nSelezione annullata.")
            return None

# --- Funzioni di conversione --- #

def convert_object_detection(commessa, modello, pt_file_path):
    """Export a YOLO .pt to ONNX via Ultralytics (runs in the object_detection env)."""
    eprint(f"Conversione del modello: {Path(pt_file_path).name}")
    imgsz = 640
    try:
        eprint(f"Inserisci la dimensione dell'immagine (es. 640) usata per il training [default: {imgsz}]: ", end='')
        imgsz_input = input()
        if imgsz_input:
            imgsz = int(imgsz_input)
    except ValueError:
        eprint(f"Input non valido, uso il default {imgsz}")
    onnx_artifact_dir = Path(PATHS["artifacts"]) / commessa / modello / "onnx_models"
    onnx_artifact_dir.mkdir(parents=True, exist_ok=True)
    final_onnx_path = onnx_artifact_dir / f"{Path(pt_file_path).stem}.onnx"
    try:
        from ultralytics import YOLO

        exported = Path(YOLO(str(pt_file_path)).export(format="onnx", opset=12, imgsz=imgsz))
        if not exported.exists():
            raise FileNotFoundError(f"File ONNX non trovato in {exported} dopo la conversione.")
        os.replace(exported, final_onnx_path)
        eprint(f"\nConversione ONNX completata. Modello salvato in: {final_onnx_path}")
    except Exception as e:  # noqa: BLE001
        eprint(f"--- ERRORE durante la conversione ONNX ---\nErrore: {e}")
        sys.exit(1)

def convert_object_detection_rfdetr(commessa, modello, pth_file_path):
    """Export an RF-DETR ``.pth`` checkpoint to ONNX (runs in the rfdetr env).

    ``RFDETR.from_checkpoint`` infers the correct variant (nano/small/.../seg)
    from the checkpoint itself, so no config lookup is needed. The produced ONNX
    is named ``<run>_best.onnx`` (from the run folder) to match the train-time
    export naming and stay discoverable by the model picker.
    """
    eprint(f"Conversione del checkpoint RF-DETR: {Path(pth_file_path).name}")
    # RF-DETR prints Unicode tables; force UTF-8 so the Windows cp1252 codepage
    # does not crash the export with UnicodeEncodeError.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    onnx_dir = Path(PATHS["artifacts"]) / commessa / modello / "onnx_models"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    run_name = Path(pth_file_path).parent.name or Path(pth_file_path).stem
    final_onnx_path = onnx_dir / f"{run_name}_best.onnx"
    export_dir = onnx_dir / f"{run_name}_export"
    try:
        from rfdetr import RFDETR

        model = RFDETR.from_checkpoint(str(pth_file_path))
        # verbose=False: don't dump the whole ONNX graph to the console.
        model.export(output_dir=str(export_dir), opset_version=17, verbose=False)
        produced = sorted(export_dir.glob("*.onnx"))
        if not produced:
            raise FileNotFoundError(f"Nessun file ONNX prodotto in {export_dir}")
        os.replace(produced[0], final_onnx_path)
        shutil.rmtree(export_dir, ignore_errors=True)
        eprint(f"\nConversione ONNX completata. Modello salvato in: {final_onnx_path}")
    except Exception as e:  # noqa: BLE001
        eprint(f"--- ERRORE durante la conversione ONNX ---\nErrore: {e}")
        sys.exit(1)

def convert_classification(commessa, modello, ckpt_pt_path):
    """Export a classification .pt checkpoint to ONNX (runs in the classification env)."""
    eprint(f"Conversione del modello: {Path(ckpt_pt_path).name}")
    onnx_dir = Path(PATHS["artifacts"]) / commessa / modello / "onnx_models"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    output_onnx_path = onnx_dir / f"{Path(ckpt_pt_path).stem}.onnx"
    try:
        # The classification env now provides torch; rebuild from the checkpoint.
        sys.path.insert(0, str(Path(PATHS["scripts"]) / "classification"))
        import torch
        from model.image_classification_model import ImageClassificationModel

        state = torch.load(str(ckpt_pt_path), map_location="cpu", weights_only=True)
        h, w, c = (int(x) for x in state["input_shape"])
        cfg = {"model": {"input_shape": state["input_shape"], "num_classes": int(state["num_classes"]),
                         "dropout": 0.0, "gaussian_noise": 0.0}}
        model = ImageClassificationModel(cfg, pretrained=False)
        model.load_state_dict(state["state_dict"])
        model.eval()
        torch.onnx.export(
            model, torch.randn(1, c, h, w), str(output_onnx_path),
            input_names=["input"], output_names=["output"], opset_version=12,
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        )
        eprint(f"\nConversione ONNX completata. Modello salvato in: {output_onnx_path}")
    except Exception as e:  # noqa: BLE001
        eprint(f"--- ERRORE durante la conversione ONNX ---\nErrore: {e}")
        sys.exit(1)

def convert_segmentation(commessa, modello, ckpt_file_path):
    eprint(f"Conversione del checkpoint: {Path(ckpt_file_path).name}")
    original_config_path = Path(PATHS["data"]) / commessa / modello / "config.yaml"
    with open(original_config_path) as f:
        config = yaml.safe_load(f)
    temp_config_path = None
    try:
        temp_config_file = Path(f"temp_config_export_{os.getpid()}.yaml")
        with open(temp_config_file, 'w') as tmp_f:
            config['inference'] = {'model_path': os.path.relpath(ckpt_file_path, PATHS["ai_projects_root"])}
            yaml.dump(config, tmp_f)
            temp_config_path = tmp_f.name
        convert_script_path = PATHS["segmentation_export"]
        final_output_dir = Path(PATHS["artifacts"]) / commessa / modello / "onnx_models"
        final_output_dir.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, convert_script_path, "--config", temp_config_path, "--output_dir", str(final_output_dir)]
        eprint(f"Eseguo comando: {' '.join(command)}")
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        eprint(f"Conversione ONNX completata. Output dello script:\n{result.stdout}")
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        eprint("--- ERRORE durante la conversione ONNX ---")
        if isinstance(e, subprocess.CalledProcessError):
            eprint(f"Return code: {e.returncode}\n--- STDOUT ---\n{e.stdout}\n--- STDERR ---\n{e.stderr}")
        else:
            eprint(f"Errore: {e}")
        sys.exit(1)
    finally:
        if temp_config_path and os.path.exists(temp_config_path):
            os.remove(temp_config_path)

def convert_anomaly_detection(commessa, modello):
    onnx_dir = Path(PATHS["artifacts"]) / commessa / modello / "onnx_models"
    if not onnx_dir.exists():
        raise FileNotFoundError(f"La cartella 'onnx_models' non esiste in: {onnx_dir}")
    item_list = sorted(glob.glob(str(onnx_dir / "**/*.onnx"), recursive=True), key=os.path.getctime, reverse=True)
    if not item_list:
        raise FileNotFoundError(f"Nessun file modello ONNX (.onnx) trovato in {onnx_dir}")
    selected_item = select_item_from_list(item_list, "modello (.onnx)")
    if not selected_item:
        sys.exit(0)
    eprint(f"Modello ONNX gia presente: {selected_item}")

def main():
    parser = argparse.ArgumentParser(description="Esporta un modello addestrato in formato ONNX.")
    parser.add_argument("commessa", help="Numero della commessa (es. 1230)")
    parser.add_argument("modello", nargs='?', help="Nome del modello (opzionale)")
    parser.add_argument("--stage", choices=['select_modello', 'select_and_export'], required=True)
    args = parser.parse_args()

    try:
        if args.stage == 'select_modello':
            artifacts_commessa_path = Path(PATHS["artifacts"]) / args.commessa
            if not artifacts_commessa_path.exists():
                eprint(f"ERRORE: La cartella artifacts per la commessa '{args.commessa}' non esiste.")
                sys.exit(1)
            modelli_in_artifacts = sorted([d.name for d in artifacts_commessa_path.iterdir() if d.is_dir()])
            if not modelli_in_artifacts:
                eprint(f"ERRORE: Nessun modello trovato nella cartella artifacts per la commessa '{args.commessa}'.")
                sys.exit(1)
            selected_modello = select_item_from_list(modelli_in_artifacts, "modello")
            if not selected_modello:
                sys.exit(0)
            model_type = get_model_type_from_config(args.commessa, selected_modello)
            print(f"{selected_modello} {model_type}")

        elif args.stage == 'select_and_export':
            commessa, modello = args.commessa, args.modello
            if not modello:
                eprint("ERRORE: Il nome del modello è richiesto per questa fase.")
                sys.exit(1)
            model_type = get_model_type_from_config(commessa, modello)
            models_path = Path(PATHS["artifacts"]) / commessa / modello / "models"
            if not models_path.exists():
                raise FileNotFoundError(f"La cartella 'models' non esiste in: {models_path}")
            eprint(f"\nRicerca modelli in: {models_path}")
            item_list, item_type_str = [], ""
            if model_type == 'object_detection':
                item_list = sorted(glob.glob(str(models_path / "**/*.pt"), recursive=True), key=os.path.getctime, reverse=True)
                item_type_str = "modello (.pt)"
            elif model_type == 'yolo_segmentation':
                item_list = sorted(glob.glob(str(models_path / "**/*.pt"), recursive=True), key=os.path.getctime, reverse=True)
                item_type_str = "modello (.pt)"
            elif model_type in ('object_detection_rfdetr', 'rfdetr_segmentation'):
                item_list = sorted(glob.glob(str(models_path / "**/*.pth"), recursive=True), key=os.path.getctime, reverse=True)
                item_type_str = "checkpoint (.pth)"
            elif model_type == 'classification':
                item_list = sorted(glob.glob(str(models_path / "**/*.pt"), recursive=True), key=os.path.getctime, reverse=True)
                item_type_str = "modello (.pt)"
            elif model_type == 'segmentation':
                item_list = sorted(glob.glob(str(models_path / "**/*.ckpt"), recursive=True), key=os.path.getctime, reverse=True)
                item_type_str = "checkpoint (.ckpt)"
            elif model_type == 'anomaly_detection':
                convert_anomaly_detection(commessa, modello)
                return
            else:
                eprint(f"Tipo di modello '{model_type}' non supportato per l'esportazione.")
                sys.exit(1)
            if not item_list:
                raise FileNotFoundError(f"Nessun file/cartella modello compatibile (tipo: {item_type_str}) trovato in {models_path}")
            display_base = str(models_path) if model_type in (
                "object_detection", "yolo_segmentation",
                "object_detection_rfdetr", "rfdetr_segmentation") else None
            selected_item = select_item_from_list(item_list, item_type_str, display_base=display_base)
            if not selected_item:
                sys.exit(0)
            if model_type == 'classification':
                convert_classification(commessa, modello, selected_item)
            elif model_type == 'object_detection':
                convert_object_detection(commessa, modello, selected_item)
            elif model_type == 'yolo_segmentation':
                convert_object_detection(commessa, modello, selected_item)
            elif model_type in ('object_detection_rfdetr', 'rfdetr_segmentation'):
                convert_object_detection_rfdetr(commessa, modello, selected_item)
            elif model_type == 'segmentation':
                convert_segmentation(commessa, modello, selected_item)

    except (FileNotFoundError, ValueError) as e:
        eprint(f"ERRORE: {e}")
        sys.exit(1)
    except (KeyboardInterrupt, EOFError):
        eprint("\nOperazione annullata dall'utente.")
        sys.exit(0)

if __name__ == "__main__":
    main()
