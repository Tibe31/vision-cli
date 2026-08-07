"""Vision CLI — unified Python launcher.

Replaces the former Windows-only ``scripts/bat/*.bat`` orchestration with a
single, testable Python entry point. It renders the interactive menu, resolves
paths and the per-task uv environments, and launches each task with the right
interpreter (see ``cli_utils``).

Run the interactive menu::

    python cli.py

Or invoke a command directly. With ``modello`` on the command line the run is
**non-interactive**: the model entry is resolved by name and no prompt is
shown (missing flags fall back to defaults) — scriptable and CI-friendly::

    python cli.py train <commessa> [modello]
    python cli.py test  <commessa> [modello] [--conf-thres X] [--model-path P]
                                   [--input-size H W] [--mode pytorch|onnx] [--run B]
    python cli.py evaluate <commessa> [modello] [--model-path P] [--split val] [--run B]
    python cli.py compare  <commessa> [modello] --backends yolo11n,rfdetr_nano [--epochs N]
    python cli.py demo  --task detection|segmentation --backend yolo|rfdetr
                        --variant V --images DIR [--conf X]
    python cli.py new   <commessa> <modello> <model_type>
    python cli.py remove-model <commessa> [modello] [--keep-data] [--yes]
    python cli.py export-onnx <commessa>
    python cli.py export-openvino <commessa>
    python cli.py export-dataset <commessa>
    python cli.py convert-masks <commessa> [modello] [--class-values 1,2,3]
                                [--to-project <new> --type yolo_segmentation]
    python cli.py dvc-save
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

# Ensure the shared scripts/ directory is importable.
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import backends
import cli_utils
import compare_utils
import create_project
import dataset_check
import model_selector
from config_paths import PATHS

SCRIPTS = Path(PATHS["scripts"])
DATA = Path(PATHS["data"])
ARTIFACTS = Path(PATHS["artifacts"])
TEMPLATES = Path(PATHS["templates"])

ALGO_CHOICES = {
    "1": "classification",
    "2": "object_detection",
    "3": "segmentation",        # may be remapped to yolo_segmentation
    "4": "anomaly_detection",
}

# ANSI colours
BLUE, RED, YELLOW, RESET = "\033[94m", "\033[91m", "\033[93m", "\033[0m"

# `compare` trains every backend for the SAME number of epochs (fairness); when
# the user doesn't pass --epochs this shared default is used instead of each
# template's own default (which differ, e.g. YOLO 2 vs RF-DETR 50).
DEFAULT_COMPARE_EPOCHS = 50


def _pause() -> None:
    try:
        input("\nPremi Invio per tornare al menu principale...")
    except EOFError:
        pass


def _print_banner() -> None:
    try:
        import pyfiglet
        print(BLUE + pyfiglet.figlet_format("VISION").rstrip() + RESET)
    except Exception:  # noqa: BLE001 — banner is cosmetic
        print(BLUE + "VISION" + RESET)
    print(RED + "        Vision CLI - Computer Vision Platform" + RESET)


# ---------------------------------------------------------------------------
# Interactive helpers
# ---------------------------------------------------------------------------

def _list_commesse() -> list:
    if not DATA.is_dir():
        return []
    return sorted([d.name for d in DATA.iterdir() if d.is_dir()])


def _select_commessa() -> str | None:
    """Prompt for a commessa, accepting either a list index or a raw name."""
    commesse = _list_commesse()
    print("\n" + "=" * 47)
    print(" Commesse disponibili. Scegli quale usare:")
    print("=" * 47)
    if commesse:
        for i, c in enumerate(commesse, 1):
            print(f"  [{i}] {c}")
    else:
        print("  [ATTENZIONE] Nessuna commessa trovata.")
    print("=" * 47)

    raw = input("Digita il numero (indice) o il nome della commessa: ").strip()
    if not raw:
        return None
    if raw.isdigit() and 1 <= int(raw) <= len(commesse):
        return commesse[int(raw) - 1]
    return raw


def _config_file_folder(config_file) -> str | None:
    """Return the model-folder component of a ml_pipeline ``config_file`` entry.

    ``config_file`` looks like ``<commessa>/<modello>/config.yaml``; this returns
    the ``<modello>`` part, or None if it can't be determined.
    """
    if not config_file:
        return None
    parts = Path(str(config_file)).parts
    return parts[1] if len(parts) >= 2 else None


def _model_type_for(commessa: str, modello: str) -> str | None:
    """Look up a model's ``type`` from the commessa's ml_pipeline.yaml."""
    ml_path = DATA / commessa / "ml_pipeline.yaml"
    if not ml_path.exists():
        return None
    try:
        with open(ml_path) as f:
            data = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return None
    for entry in data.get("models", []):
        if entry.get("model") == modello:
            return entry.get("type")
    return None


def _validate_config_schema(cfg_path: Path, model_type: str) -> bool:
    """Validate config.yaml against the task's schema; print errors if any.

    Runs in the orchestration env *before* provisioning/launching the heavy
    task environment, so a typo'd config fails in a second with a pointed
    message instead of being silently ignored mid-training. Degrades
    gracefully (skip + warning) if pydantic is unavailable.
    """
    try:
        from config_schemas import validate_config
    except ImportError:
        print("[AVVISO] pydantic non disponibile: salto la validazione del config "
              "(esegui 'uv sync --project engine').")
        return True

    try:
        with open(cfg_path, encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    except yaml.YAMLError as exc:
        print(f"\n[ERRORE] config.yaml non e' YAML valido: {exc}")
        return False

    errors = validate_config(model_type, config)
    if not errors:
        return True

    print(f"\n[ERRORE] config.yaml non valido per il tipo '{model_type}' ({cfg_path}):")
    for err in errors:
        print(f"  - {err}")
    print("  Correggi il file e rilancia.")
    return False


def _check_model_config(commessa: str, model: dict) -> bool:
    """Verify the selected model's config.yaml exists and is valid.

    Paths are built from the ``model`` field (the folder name), so a common
    mistake is renaming the folder without updating ``model`` in ml_pipeline.yaml
    (or vice-versa). When the file exists, its content is validated against the
    task's schema (see ``config_schemas``). Returns True only if both checks
    pass; otherwise prints an actionable message and returns False.
    """
    modello = model.get("model")
    cfg = DATA / commessa / modello / "config.yaml"
    if cfg.exists():
        return _validate_config_schema(cfg, model.get("type"))

    print(f"\n[ERRORE] config.yaml non trovato per il modello '{modello}'.")
    print(f"  Atteso in: {cfg}")

    folder = _config_file_folder(model.get("config_file"))
    if folder and folder != modello:
        print(f"  ATTENZIONE: in ml_pipeline.yaml il campo 'model' e' '{modello}', ma 'config_file'")
        print(f"  punta alla cartella '{folder}'. Il campo 'model' DEVE coincidere con il nome")
        print("  della cartella del modello (i path della pipeline si costruiscono da 'model').")
        print(f"  -> imposta 'model: {folder}' oppure rinomina la cartella in '{modello}'.")

    commessa_dir = DATA / commessa
    if commessa_dir.is_dir():
        folders = sorted(d.name for d in commessa_dir.iterdir() if d.is_dir())
        if folders:
            print(f"  Cartelle modello presenti in data/data/{commessa}: {', '.join(folders)}")
    return False


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_new(commessa: str, modello: str, model_type: str) -> None:
    """Scaffold a new project and register it with DVC."""
    num_classes = class_names = None
    if model_type == "classification":
        num_classes, class_names = create_project.handle_new_classification_project(model_type)

    print("\nCreazione della struttura del progetto...")
    logs = create_project.scaffold_project(
        commessa, modello, model_type, num_classes=num_classes, class_names=class_names
    )
    for line in logs:
        print(line)

    # Register the new commessa with DVC (cwd = data root, as the BAT did).
    print("\nAggiunta della nuova commessa a DVC...")
    data_root = Path(PATHS["ai_data_root"])
    cli_utils.run_in_env(
        "engine", SCRIPTS / "dvc_add_safe.py", [f"data/{commessa}"], cwd=data_root
    )
    print(f"Commessa {commessa} aggiunta a DVC.")

    dataset_dir = DATA / commessa / modello / "dataset"
    print(f"\nLe immagini per il training vanno posizionate in:\n  {dataset_dir}")
    if model_type in ("object_detection", "object_detection_rfdetr", "yolo_segmentation", "rfdetr_segmentation"):
        seg_types = ("yolo_segmentation", "rfdetr_segmentation")
        fmt = "poligoni YOLO-seg" if model_type in seg_types else "box YOLO"
        print(f"  -> TUTTE le immagini in 'images', label {fmt} (.txt) in 'labels'.")
    elif model_type == "segmentation":
        print("  -> TUTTE le immagini in 'images', maschere binarie in 'masks' (stesso nome file).")
    elif model_type == "anomaly_detection":
        print("  -> immagini NORMALI in 'train', difetti in 'abnormal', normali in 'test'.")
    if model_type != "anomaly_detection":
        print("  NOTA: niente cartelle train/val/test manuali — lo split avviene in automatico")
        print("  al training (auto_split nel config.yaml, rapporti configurabili). Per split")
        print("  manuali: disabilita auto_split e crea tu dataset/train e dataset/val.")
    try:
        os.startfile(str(dataset_dir))  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass


def _dir_size_mb(path: Path) -> float:
    """Total size (MB) of a directory tree, 0 if missing."""
    if not path.is_dir():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / (1024 * 1024)


def cmd_remove_model(commessa: str | None = None, modello: str | None = None,
                     keep_data: bool = False, assume_yes: bool = False) -> None:
    """Remove a model from a project: its ml_pipeline.yaml entry and (by default)
    its dataset folder and artifacts.

    Destructive — deletes trained checkpoints and, unless ``--keep-data``, the
    dataset. Shows exactly what will be removed and asks for confirmation
    (``--yes`` to skip it in scripts). Handles the case where the folders were
    already deleted by hand: it still cleans the ml_pipeline.yaml entry.
    """
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("Nessuna commessa selezionata.")
        return
    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")
    model_type = model.get("type", "?")

    data_dir = DATA / commessa / modello
    artifacts_dir = ARTIFACTS / commessa / modello
    ml_path = DATA / commessa / "ml_pipeline.yaml"

    print(f"\n--- RIMOZIONE MODELLO ---\n Commessa: {commessa}\n Modello: {modello} "
          f"(tipo: {model_type})\n")
    print("Verranno rimossi:")
    print(f"  - la voce in {ml_path.name}")
    if not keep_data:
        if data_dir.is_dir():
            print(f"  - dati:      {data_dir}  ({_dir_size_mb(data_dir):.1f} MB)")
        if artifacts_dir.is_dir():
            print(f"  - artefatti: {artifacts_dir}  ({_dir_size_mb(artifacts_dir):.1f} MB)")
        if not data_dir.is_dir() and not artifacts_dir.is_dir():
            print("  - (nessuna cartella dati/artefatti trovata: pulisco solo il registro)")
    else:
        print("  (--keep-data: cartelle dati e artefatti conservate)")

    if not assume_yes:
        try:
            if input("\nConfermi la rimozione? (s/n): ").strip().lower() != "s":
                print("Operazione annullata.")
                return
        except (KeyboardInterrupt, EOFError):
            print("\nOperazione annullata.")
            return

    removed, remaining = create_project.remove_model_entry(commessa, modello)
    print(f"[OK] Voce ml_pipeline rimossa ({removed}); modelli rimanenti: {remaining}.")

    if not keep_data:
        for target in (data_dir, artifacts_dir):
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
                print(f"[OK] Rimossa cartella: {target}")
        print("\nNOTA: i dati sono versionati con DVC. Esegui 'Salva Modifiche Dati (DVC)' "
              "(menu 8) per registrare la rimozione.")
    if remaining == 0:
        print(f"\nNessun modello resta nella commessa '{commessa}' "
              f"(la cartella commessa e ml_pipeline.yaml sono state conservate).")


def cmd_train(commessa: str | None = None, modello: str | None = None,
              evaluate_after: bool = True) -> None:
    """Train a model for the selected commessa/modello.

    With ``modello`` (``vision train <commessa> <modello>``) the model entry is
    resolved by name from ml_pipeline.yaml without prompting — the
    non-interactive path. Otherwise the interactive picker is shown.

    After a successful training the quantitative evaluation runs automatically
    on the validation split (``evaluate_after=False`` / ``--no-evaluate`` to
    skip; task types without an evaluate flow are skipped silently).
    """
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("Nessuna commessa selezionata.")
        return

    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")
    model_type = model.get("type")
    backend = backends.get_backend(model_type)
    env = backends.env_for(model_type, model.get("env"))

    script = backend.train_path if backend else None
    print(f"\n--- RIEPILOGO ---\n Commessa: {commessa}\n Modello: {modello}\n"
          f" Tipo: {model_type}\n Env: {env}\n Script: {script}\n")
    if script is None or not script.exists():
        print(f"ERRORE: script di training non trovato per '{model_type}'.")
        return
    if not _check_model_config(commessa, model):
        return

    rc = cli_utils.run_in_env(env, script, [commessa, modello])
    if rc != 0:
        print(f"[AVVISO] Training terminato con codice {rc}; salto la valutazione.")
        return

    # Automatic post-training evaluation: the freshly saved checkpoint is the
    # newest one and the validation split just produced by auto_split is the
    # natural benchmark — metrics land in artifacts/<c>/<m>/metrics/metrics.json
    # after every run without extra steps (skippable with --no-evaluate).
    eval_script = backend.evaluate_path
    if evaluate_after and eval_script is not None and eval_script.exists():
        print("\n--- Valutazione automatica sul validation split ---")
        cli_utils.run_in_env(env, eval_script, [commessa, modello])


def cmd_test(commessa: str | None = None, modello: str | None = None,
             conf_thres: float | None = None, model_file: str | None = None,
             input_size: list | None = None, mode: str | None = None,
             run: str | None = None, use_onnx: bool = False,
             use_openvino: bool = False) -> None:
    """Run inference/testing for the selected commessa/modello.

    Passing ``modello`` (``vision test <commessa> <modello> [flags]``) selects
    the non-interactive path: the model entry is resolved by name and **no
    prompt is shown** — missing parameters fall back to their defaults. In the
    interactive path (menu / no modello) the behaviour is unchanged.

    Args:
        conf_thres: Confidence/threshold value (forwarded with the backend's
            flag, ``--conf-thres`` or ``--threshold``).
        model_file: Explicit checkpoint/model path, skips the task script's
            interactive selection (forwarded as ``--model-path``).
        input_size: ``[H, W]`` inference size override (segmentation only).
        mode: ``pytorch``/``onnx`` inference engine (segmentation only).
    """
    non_interactive = modello is not None
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("Nessuna commessa selezionata.")
        return

    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")
    model_type = model.get("type")

    # Let the user pick among all trained models under the project's models/
    # (normal training and/or compare runs); the choice swaps in that run's
    # backend + checkpoint, the dataset/classes/test folder stay the project's.
    explicit_model_file = model_file is not None
    runs = _discover_models(commessa, modello, model_type)
    chosen = _select_run(runs, modello, run, non_interactive)
    # --onnx/--openvino without --run: act on the newest model.
    if chosen is None and (use_onnx or use_openvino) and runs:
        chosen = runs[0]
    env_hint = model.get("env")
    if chosen:
        model_type = chosen["model_type"]
        env_hint = None
        if not explicit_model_file:
            model_file = chosen["checkpoint"]

    # Offer/apply an inference engine (checkpoint / ONNX / OpenVINO). The chosen
    # artefact is passed as --model-path and each backend's test script picks the
    # engine from the extension (.onnx / .xml). Skipped with an explicit --model-path.
    if not explicit_model_file and chosen:
        engines = [("base", chosen["checkpoint"])]
        if chosen.get("onnx") and model_type in _ONNX_TESTABLE:
            engines.append(("onnx", chosen["onnx"]))
        if chosen.get("openvino") and model_type in _OPENVINO_TESTABLE:
            engines.append(("openvino", chosen["openvino"]))
        picked = "openvino" if use_openvino else "onnx" if use_onnx else None
        if picked is None and not non_interactive and len(engines) > 1:
            labels = {"base": "base (checkpoint)", "onnx": "ONNX", "openvino": "OpenVINO"}
            print("\nEngine di inferenza:")
            for i, (name, _) in enumerate(engines, 1):
                print(f"  [{i}] {labels[name]}")
            raw = input(f"Quale engine? [1-{len(engines)}, Invio = 1]: ").strip()
            idx = int(raw) if raw.isdigit() and 1 <= int(raw) <= len(engines) else 1
            picked = engines[idx - 1][0]
        if picked and picked != "base":
            avail = dict(engines)
            if picked in avail:
                model_file = avail[picked]
                print(f"[INFO] Engine: {picked} -> {model_file}")
            else:
                print(f"[AVVISO] Engine '{picked}' non disponibile per questo modello; "
                      "uso il checkpoint.")

    backend = backends.get_backend(model_type)
    if backend is None:
        print(f"ERRORE: tipo di modello sconosciuto '{model_type}'.")
        return
    env = backends.env_for(model_type, env_hint)

    # Validate the project's config.yaml (against its own type); the run override
    # only swaps the backend + checkpoint, the dataset/classes are shared.
    if not _check_model_config(commessa, model):
        return

    test_folder = ARTIFACTS / commessa / modello / "test_folder"
    output_path = ARTIFACTS / commessa / modello / "output"
    model_path = ARTIFACTS / commessa / modello / "models"

    # Auto-populate the test folder from the validation split. A marker file
    # records that the folder was auto-filled (not hand-populated by the user):
    # a later re-training can produce a different split, so an auto-filled folder
    # is refreshed to track the latest one — while a user-provided test folder
    # (no marker) is never touched.
    if backend.needs_test_folder:
        val_split = DATA / commessa / modello / "tmp_split" / "val"
        marker = test_folder / ".auto_from_val_split"
        if not test_folder.is_dir():
            if val_split.is_dir():
                print(f"Copio i dati di validazione in {test_folder}...")
                shutil.copytree(val_split, test_folder)
                marker.write_text("", encoding="utf-8")
            else:
                print(f"ATTENZIONE: cartella di test non trovata e nessun '{val_split}'.")
        elif marker.exists() and val_split.is_dir():
            print(f"Aggiorno i dati di test dallo split di validazione piu' recente ({test_folder})...")
            shutil.rmtree(test_folder, ignore_errors=True)
            shutil.copytree(val_split, test_folder)
            marker.write_text("", encoding="utf-8")

    extra: list = []
    if conf_thres is not None:
        extra += [backend.test_conf_flag, str(conf_thres)]
    elif not non_interactive:
        conf = input("\nInserisci la confidence/threshold (0-1) o premi Invio per i default: ").strip()
        if conf:
            extra += [backend.test_conf_flag, conf]
    if backend.supports_input_size:
        if input_size:
            extra += ["--input-size", *[str(v) for v in input_size]]
        elif not non_interactive:
            size = input("Input size per l'inferenza 'H W' (es. 1024 1024) o Invio per il default: ").strip()
            if size:
                extra += ["--input-size", *size.split()]
    if model_file:
        extra += ["--model-path", model_file]
    if mode:
        if model_type == "segmentation":
            extra += ["--mode", mode]
        else:
            print(f"ATTENZIONE: --mode e' supportato solo dalla segmentation; ignorato per '{model_type}'.")

    script = backend.test_path
    if not script.exists():
        print(f"ERRORE: script di test non trovato per '{model_type}'.")
        return

    cli_utils.run_in_env(
        env, script, [commessa, modello, str(test_folder), str(output_path), str(model_path), *extra]
    )


def cmd_evaluate(commessa: str | None = None, modello: str | None = None,
                 model_file: str | None = None, split: str | None = None,
                 run: str | None = None) -> None:
    """Quantitative evaluation of a trained model on a labelled split.

    Produces real metrics per task (mAP for detection, IoU/Dice for
    segmentation, accuracy/F1/AUC for classification), printed and saved to
    ``artifacts/<commessa>/<modello>/metrics/metrics.json``. The evaluate
    scripts are non-interactive: without ``--model-path`` the newest
    checkpoint is used.
    """
    non_interactive = modello is not None
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("Nessuna commessa selezionata.")
        return

    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")
    model_type = model.get("type")

    # Same as `test`: pick which trained model under models/ to evaluate.
    runs = _discover_models(commessa, modello, model_type)
    chosen = _select_run(runs, modello, run, non_interactive)
    env_hint = model.get("env")
    if chosen:
        model_type = chosen["model_type"]
        env_hint = None
        if model_file is None:
            model_file = chosen["checkpoint"]

    backend = backends.get_backend(model_type)
    if backend is None:
        print(f"ERRORE: tipo di modello sconosciuto '{model_type}'.")
        return
    script = backend.evaluate_path
    if script is None:
        print(f"Il tipo '{model_type}' non ha una valutazione quantitativa dedicata.")
        if model_type == "anomaly_detection":
            print("Le metriche (AUROC/F1) sono riportate dallo stage di test di anomalib.")
        return
    if not script.exists():
        print(f"ERRORE: script di valutazione non trovato per '{model_type}'.")
        return
    if not _check_model_config(commessa, model):
        return

    env = backends.env_for(model_type, env_hint)
    extra: list = []
    if model_file:
        extra += ["--model-path", model_file]
    if split:
        extra += ["--split", split]
    cli_utils.run_in_env(env, script, [commessa, modello, *extra])


# Standalone COCO-pretrained playground: backend -> (uv env, demo script).
# Independent of ml_pipeline.yaml/projects — just a model + a folder of images.
DEMO_BACKENDS = {
    "yolo": ("object_detection", "object_detection/demo.py"),
    "rfdetr": ("object_detection_rfdetr", "object_detection_rfdetr/demo.py"),
}


def cmd_demo(images: str | None = None, backend: str | None = None,
             variant: str | None = None, output: str | None = None,
             conf: float | None = None, task: str | None = None) -> None:
    """Run a COCO-pretrained model on any folder of images (no project needed).

    A quick playground: pick a task (object detection or instance
    segmentation) and a backend (Ultralytics YOLO or RF-DETR), point it at a
    folder, and get annotated images with real COCO class names. Weights are
    auto-downloaded on first use.
    """
    if task is None:
        print("\nScegli il task:")
        print("  1. Object detection (box)\n  2. Instance segmentation (maschere)")
        task = {"1": "detection", "2": "segmentation"}.get(input("Inserisci il numero (1-2): ").strip())
    if task not in ("detection", "segmentation"):
        print("[ERRORE] Task non valido.")
        return

    if backend is None:
        print("\nScegli il modello pre-addestrato (COCO):")
        print("  1. Ultralytics YOLO\n  2. RF-DETR (Roboflow)")
        choice = input("Inserisci il numero (1-2): ").strip()
        backend = {"1": "yolo", "2": "rfdetr"}.get(choice)
    if backend not in DEMO_BACKENDS:
        print("[ERRORE] Backend non valido.")
        return

    if not images:
        images = input("Cartella con le immagini da analizzare: ").strip().strip('"')
    if not images or not Path(images).is_dir():
        print(f"[ERRORE] Cartella immagini non valida: {images}")
        return

    if not variant:
        default = "yolo11n" if backend == "yolo" else "nano"
        hint = ("yolo11n/s/m, yolov8n, ..." if backend == "yolo"
                else "nano/small/medium/large")
        variant = input(f"Variante/taglia [{hint}] (Invio = {default}): ").strip() or default

    env, script_rel = DEMO_BACKENDS[backend]
    if output is None:
        output = str(ARTIFACTS / "_demo" / f"{backend}_{task}_{variant}")

    extra: list = ["--images", images, "--output", output,
                   "--variant", variant, "--task", task]
    if conf is not None:
        extra += ["--conf", str(conf)]
    print(f"\n Task: {task}\n Backend: {backend}\n Variante: {variant}\n"
          f" Immagini: {images}\n Output: {output}\n")
    cli_utils.run_in_env(env, SCRIPTS / script_rel, extra)


def _run_checkpoint(models_dir: Path, run_name: str) -> Path | None:
    """Newest trained checkpoint file under ``models/<run_name>`` (or None)."""
    run_dir = models_dir / run_name
    candidates = list(run_dir.rglob("best.pt")) + list(run_dir.rglob("checkpoint_best_total.pth"))
    if not candidates:
        candidates = list(run_dir.rglob("*.pt")) + list(run_dir.rglob("*.pth"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _infer_model_type(project_type: str, ckpt: Path) -> str:
    """Infer a checkpoint's backend from the project family + checkpoint kind.

    Within a family that ships two backends, the checkpoint format disambiguates
    them: Ultralytics writes ``.pt``, RF-DETR writes ``.pth``. Families with a
    single backend (SMP segmentation, classification, anomaly) keep the project's
    own type. This is what lets a project's ``models/`` dir hold both a YOLO and
    an RF-DETR run (e.g. from ``compare``) and still test the right one.
    """
    is_pth = ckpt.suffix.lower() == ".pth"
    if project_type in ("object_detection", "object_detection_rfdetr"):
        return "object_detection_rfdetr" if is_pth else "object_detection"
    if project_type in ("yolo_segmentation", "rfdetr_segmentation"):
        return "rfdetr_segmentation" if is_pth else "yolo_segmentation"
    return project_type


def _find_onnx(onnx_dir: Path, name: str) -> str | None:
    """Locate a run's exported ONNX (naming differs across backends)."""
    for cand in (onnx_dir / f"{name}_best.onnx", onnx_dir / f"{name}.onnx"):
        if cand.exists():
            return str(cand)
    return None


def _find_openvino(ov_dir: Path, name: str) -> str | None:
    """Locate a run's exported OpenVINO IR (``.xml``), converted from its ONNX.

    Mirrors the ONNX naming: the IR lives in ``openvino_models/<stem>/<stem>.xml``
    where ``<stem>`` is the ONNX stem (``<run>_best`` or ``<name>``).
    """
    for stem in (f"{name}_best", name):
        cand = ov_dir / stem / f"{stem}.xml"
        if cand.exists():
            return str(cand)
    return None


def _discover_models(commessa: str, modello: str, project_type: str) -> list:
    """List every trained model under the project's ``models/`` dir.

    Handles both layouts: a run **sub-directory** holding a checkpoint
    (Ultralytics YOLO / RF-DETR, incl. ``compare`` runs) and a **flat**
    checkpoint file directly in ``models/`` (classification, SMP segmentation).
    Each entry is ``{run_name, model_type, checkpoint, onnx}`` (``onnx`` is the
    matching export or None), sorted newest first. Regardless of how a run was
    produced (normal training or ``compare``).
    """
    models_dir = ARTIFACTS / commessa / modello / "models"
    onnx_dir = ARTIFACTS / commessa / modello / "onnx_models"
    ov_dir = ARTIFACTS / commessa / modello / "openvino_models"
    if not models_dir.is_dir():
        return []
    found: dict[str, Path] = {}  # run/model name -> checkpoint
    for entry in models_dir.iterdir():
        if entry.is_dir():
            ckpt = _run_checkpoint(models_dir, entry.name)
            if ckpt is not None:
                found[entry.name] = ckpt
        elif entry.suffix.lower() in (".pt", ".pth", ".ckpt"):
            found.setdefault(entry.stem, entry)
    runs = [{"run_name": name,
             "model_type": _infer_model_type(project_type, ckpt),
             "checkpoint": str(ckpt),
             "onnx": _find_onnx(onnx_dir, name),
             "openvino": _find_openvino(ov_dir, name),
             "_mtime": ckpt.stat().st_mtime}
            for name, ckpt in found.items()]
    runs.sort(key=lambda r: r["_mtime"], reverse=True)
    for r in runs:
        r.pop("_mtime", None)
    return runs


def _select_run(runs: list, modello: str, run_arg: str | None,
                non_interactive: bool):
    """Choose which trained model (a ``_discover_models`` entry) to use.

    Returns the chosen run dict, or None to let the task script fall back to its
    own newest-checkpoint default. ``run_arg`` matches a run by name (exact or
    substring, so ``rfdetr_nano`` finds ``cmp_rfdetr_nano``). A single model is
    returned without a prompt; with several, the interactive path lists them
    (newest first, default = newest); non-interactive without ``run_arg`` yields
    None (unchanged default behaviour).
    """
    if not runs:
        if run_arg:
            print(f"[AVVISO] Nessun modello '{run_arg}' in models/; uso il default del progetto.")
        return None
    if run_arg:
        for r in runs:
            if run_arg == r["run_name"] or run_arg in r["run_name"]:
                print(f"[INFO] Modello: {r['run_name']} ({r['model_type']}).")
                return r
        print(f"[AVVISO] Nessun modello '{run_arg}' in models/; uso il default del progetto.")
        return None
    if non_interactive:
        return None
    if len(runs) == 1:
        return runs[0]
    print(f"\nModelli disponibili per '{modello}' (in models/):")
    for i, r in enumerate(runs, 1):
        tag = "  <- piu' recente" if i == 1 else ""
        print(f"  [{i}] {r['run_name']}  ({r['model_type']}){tag}")
    raw = input(f"Quale modello usare? [1-{len(runs)}, Invio = 1]: ").strip()
    idx = int(raw) if raw.isdigit() and 1 <= int(raw) <= len(runs) else 1
    r = runs[idx - 1]
    print(f"[INFO] Modello: {r['run_name']} ({r['model_type']}).")
    return r


# Backends whose test script accepts an ONNX file via --model-path (Ultralytics
# loads .onnx natively; the segmentation, classification and RF-DETR-detection
# scripts infer the engine from the extension). RF-DETR *segmentation* ONNX
# (masks) is not supported yet.
_ONNX_TESTABLE = {"object_detection", "yolo_segmentation", "segmentation",
                  "classification", "object_detection_rfdetr"}

# Backends whose test script runs the OpenVINO IR (.xml) via --model-path.
# Ultralytics YOLO runs the IR wrapped in its *_openvino_model layout; the
# classification / RF-DETR / SMP-segmentation scripts run it via the OpenVINO
# runtime directly (reusing their own postprocessing).
_OPENVINO_TESTABLE = {"classification", "object_detection_rfdetr",
                      "object_detection", "yolo_segmentation", "segmentation"}


def cmd_compare(commessa: str | None = None, modello: str | None = None,
                backends_arg: str | None = None, epochs: int | None = None) -> None:
    """Train several backends on the same dataset and compare them (decision tool).

    Answers "which model is better for my data?": trains each backend
    sequentially on the project's labelled dataset (same split via a shared
    seed, same epochs), then reports mAP, inference latency and model size plus
    a trade-off verdict. Sequential by design — two trainings on one GPU would
    contend for VRAM/compute and corrupt the timing.

    Every backend trains for the same number of epochs (shared ``--epochs``, or
    :data:`DEFAULT_COMPARE_EPOCHS`) — otherwise each backend would fall back to
    its own template default (YOLO 2 vs RF-DETR 50) and the comparison would be
    meaningless.
    """
    interactive = commessa is None
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("Nessuna commessa selezionata.")
        return
    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")

    if not backends_arg:
        backends_arg = input(
            "\nNOTA: 'compare' ADDESTRA da zero ogni backend, in sequenza (una GPU), "
            "e poi li confronta — puo' richiedere molto tempo.\n"
            "Backend da confrontare, separati da virgola.\n"
            "  YOLO:  yolo11n / yolov8s / yolov5m / yolov9c ...  "
            "(v5/v8/v9/v10/v11, taglia n<s<m<l<x; -seg SOLO v8/v11: yolo11n-seg, yolov8s-seg)\n"
            "  RF-DETR:  rfdetr_nano|small|medium|large  "
            "(rfdetr_seg_* per la segmentation)\n"
            "  es. detection:    yolo11n,yolov8n,rfdetr_nano\n"
            "  es. segmentation: yolo11n-seg,rfdetr_seg_nano\n> "
        ).strip()
    backend_list = [b.strip() for b in backends_arg.split(",") if b.strip()]
    ok, task = compare_utils.is_comparable_set(backend_list)
    if not ok:
        print("[ERRORE] Servono >=2 backend della stessa famiglia (tutti detection "
              "oppure tutti segmentation). Es: yolo11n,rfdetr_nano")
        return

    # Pre-flight 1 — catch unusable model strings before the long GPU run
    # (e.g. yolov5n-seg: YOLO segmentation is v8/v11 only).
    bad = [msg for b in backend_list if (msg := compare_utils.invalid_backend_reason(b))]
    if bad:
        print("[ERRORE] Backend non validi:")
        for msg in bad:
            print(f"  - {msg}")
        return

    # Pre-flight 2 — compare needs YOLO-format labels (box for detection, polygons
    # for segmentation) in dataset/labels/. A PyTorch semantic-segmentation project
    # ships raster masks/ instead and is a different, non-comparable data format.
    dataset_dir = DATA / commessa / modello / "dataset"
    labels_dir = dataset_dir / "labels"
    if not (labels_dir.is_dir() and any(labels_dir.glob("*.txt"))):
        print(f"[ERRORE] Nessuna label YOLO (.txt) trovata in {labels_dir}.")
        if (dataset_dir / "masks").is_dir():
            print("  Questo progetto usa MASCHERE raster (segmentation semantica PyTorch),")
            print("  un formato diverso. La instance segmentation YOLO/RF-DETR richiede label")
            print("  a POLIGONI in dataset/labels/ — i due formati non sono confrontabili.")
        else:
            print("  compare richiede un dataset con label YOLO in dataset/labels/ "
                  "(box per detection, poligoni per segmentation).")
        return

    cfg_path = DATA / commessa / modello / "config.yaml"
    if not cfg_path.exists():
        print(f"[ERRORE] config.yaml non trovato: {cfg_path}")
        return
    base_config = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    original_cfg_text = cfg_path.read_text(encoding="utf-8")
    artifacts_root = ARTIFACTS / commessa / modello
    metrics_dir = artifacts_root / "metrics"
    metrics_json = metrics_dir / "metrics.json"
    # compare reuses each backend's per-model evaluate, which writes into the
    # project's own metrics/ (metrics.json + a val_run/ from YOLO). Snapshot that
    # state so we can restore it afterwards — the authoritative comparison lives
    # in compare/, and the project's metrics/ must not be left holding one
    # backend's stale numbers.
    original_metrics = metrics_json.read_text(encoding="utf-8") if metrics_json.exists() else None
    val_run_existed = (metrics_dir / "val_run").exists()

    # Shared epoch count — the same for every backend, or the comparison is unfair
    # (each template default differs). Prompt in the menu; default when scripted.
    if epochs is None:
        if interactive:
            raw = input(f"\nEpoche per OGNI backend (confronto equo) "
                        f"[{DEFAULT_COMPARE_EPOCHS}]: ").strip()
            epochs = int(raw) if raw.isdigit() and int(raw) > 0 else DEFAULT_COMPARE_EPOCHS
        else:
            epochs = DEFAULT_COMPARE_EPOCHS

    print(f"\n--- CONFRONTO {task} — {epochs} epoche/backend: {', '.join(backend_list)} ---")
    print("ADDESTRAMENTO SEQUENZIALE di ogni backend, poi confronto (una GPU: il "
          "parallelo causerebbe OOM e timing falsati).\n")

    results: list = []
    try:
        for backend in backend_list:
            model_type = compare_utils.model_type_for_backend(backend)
            be = backends.get_backend(model_type)
            if be is None:
                print(f"[WARN] backend '{backend}' -> tipo sconosciuto '{model_type}', salto.")
                continue
            env = backends.env_for(model_type, None)
            run_name = f"cmp_{backend}".replace("/", "_").replace(".", "_")

            # Generate this backend's config (native format + shared params) and
            # write it in place; restored from original_cfg_text in `finally`.
            cfg = compare_utils.build_backend_config(
                model_type, backend, base_config, run_name, TEMPLATES,
                epochs=epochs, seed=int((base_config.get("auto_split") or {}).get("seed", 42)),
            )
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

            print(f"\n=== [{backend}] tipo={model_type} env={env} run={run_name} ===")
            rc = cli_utils.run_in_env(env, be.train_path, [commessa, modello])
            if rc != 0:
                print(f"[WARN] training di '{backend}' fallito (rc={rc}); salto.")
                results.append({"backend": backend})
                continue
            # Remove any prior metrics.json so a failed evaluate can't leave the
            # previous backend's numbers to be misread as this one's.
            if metrics_json.exists():
                metrics_json.unlink()
            if be.evaluate_path:
                cli_utils.run_in_env(env, be.evaluate_path, [commessa, modello])

            row = {"backend": backend, "model_type": model_type, "run_name": run_name}
            if metrics_json.exists():
                import json
                data = json.loads(metrics_json.read_text(encoding="utf-8")).get("metrics", {})
                row["mAP50"] = data.get("mAP50")
                row["mAP50_95"] = data.get("mAP50-95")
                row["ms_per_image"] = data.get("inference_ms_per_image")
            # Record the checkpoint so the model stays selectable for test/evaluate.
            ckpt = _run_checkpoint(artifacts_root / "models", run_name)
            row["checkpoint"] = str(ckpt) if ckpt else None
            row["size_mb"] = ckpt.stat().st_size / (1024 * 1024) if ckpt else None
            results.append(row)
    finally:
        cfg_path.write_text(original_cfg_text, encoding="utf-8")  # always restore
        # Restore the project's metrics/ to its pre-compare state: the leftover
        # metrics.json would otherwise describe a throwaway cmp_* run, not the
        # project's real model.
        if original_metrics is not None:
            metrics_json.parent.mkdir(parents=True, exist_ok=True)
            metrics_json.write_text(original_metrics, encoding="utf-8")
        elif metrics_json.exists():
            metrics_json.unlink()
        val_run = metrics_dir / "val_run"
        if val_run.exists() and not val_run_existed:
            shutil.rmtree(val_run, ignore_errors=True)

    if not results:
        print("[ERRORE] Nessun risultato raccolto.")
        return

    table = compare_utils.render_table(task, commessa, modello, results)
    verdict = compare_utils.verdict(results)
    print("\n" + table + "\n\n" + verdict)

    # Persist the comparison report.
    out_dir = artifacts_root / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    import json
    (out_dir / "comparison.json").write_text(
        json.dumps({"task": task, "commessa": commessa, "modello": modello,
                    "results": results}, indent=2), encoding="utf-8")
    (out_dir / "comparison.md").write_text(
        f"# Confronto {commessa}/{modello} ({task})\n\n```\n{table}\n```\n\n{verdict}\n",
        encoding="utf-8")
    print(f"\nReport: {out_dir / 'comparison.md'}")


def cmd_export_dataset(commessa: str | None = None, modello: str | None = None) -> None:
    """Export a project's YOLO-labelled dataset to COCO format."""
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("Nessuna commessa selezionata.")
        return

    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")

    out_dir = ARTIFACTS / commessa / modello / "coco_export"
    script = SCRIPTS / "object_detection_rfdetr" / "export_dataset.py"
    # Runs in the rfdetr env (it provides `supervision`, which does the conversion).
    cli_utils.run_in_env(
        "object_detection_rfdetr", script,
        [commessa, modello, "--format", "coco", "--out", str(out_dir)],
    )


def _set_names_nc(cfg_path: Path, names: dict) -> None:
    """Rewrite the ``names``/``nc`` fields of an instance-seg config.yaml."""
    if not cfg_path.exists():
        return
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg["names"] = names
    cfg["nc"] = len(names)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def _scaffold_iseg_project(commessa: str, source: str, target: str,
                           project_type: str, n_classes: int) -> Path | None:
    """Create an instance-seg project and copy the source images into it.

    Scaffolds ``<commessa>/<target>`` (type ``project_type``), copies the source
    segmentation project's images into its ``dataset/images/`` and sets
    ``names``/``nc`` from the class count. Returns the new labels dir (where the
    converter should write) or None on failure.
    """
    src_images = DATA / commessa / source / "dataset" / "images"
    if not src_images.is_dir():
        print(f"[ERRORE] Immagini sorgente non trovate: {src_images}")
        return None

    print(f"[SCAFFOLD] Nuovo progetto instance-seg '{target}' (tipo {project_type})...")
    for log in create_project.scaffold_project(commessa, target, project_type):
        print(log)

    dst_dataset = DATA / commessa / target / "dataset"
    dst_images = dst_dataset / "images"
    dst_images.mkdir(parents=True, exist_ok=True)
    copied = 0
    for img in sorted(src_images.iterdir()):
        if img.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            shutil.copy2(img, dst_images / img.name)
            copied += 1
    print(f"[SCAFFOLD] Copiate {copied} immagini in {dst_images}")

    names = ({0: "oggetto"} if n_classes == 1
             else {i: f"classe_{i}" for i in range(n_classes)})
    _set_names_nc(DATA / commessa / target / "config.yaml", names)
    return dst_dataset / "labels"


def cmd_convert_masks(commessa: str | None = None, modello: str | None = None,
                      out: str | None = None, class_values: str | None = None,
                      min_area: float | None = None, epsilon: float | None = None,
                      to_project: str | None = None,
                      project_type: str | None = None) -> None:
    """Convert a segmentation project's raster masks to YOLO-seg polygon labels.

    Bridges a PyTorch semantic-segmentation dataset (``dataset/masks/``) into the
    instance-segmentation format (``dataset/labels/`` polygons), so the same data
    can feed a ``yolo_segmentation`` / ``rfdetr_segmentation`` project (and be
    used with ``compare``). Runs in the ``segmentation`` env (opencv/numpy/PIL).

    With ``to_project`` set this is a **one-shot** flow: it scaffolds a new
    instance-seg project (``project_type``, default ``yolo_segmentation``),
    copies the images and writes the converted labels straight into it, leaving a
    project that is immediately trainable / comparable (no manual copying).
    """
    interactive = commessa is None
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("Nessuna commessa selezionata.")
        return

    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")

    # In the menu, offer the one-shot flow (create a ready-to-train instance-seg
    # project) instead of just writing labels in place.
    if interactive and not to_project:
        ans = input(
            "\nCreare un NUOVO progetto instance-seg con immagini+label convertite?\n"
            "  Nome nuovo progetto (Invio = scrivi solo le label in-place): "
        ).strip()
        if ans:
            to_project = ans
            t = input("  Tipo [1=yolo_segmentation (default), 2=rfdetr_segmentation]: ").strip()
            project_type = "rfdetr_segmentation" if t == "2" else "yolo_segmentation"

    # One-shot mode: build the destination instance-seg project first, then aim
    # the converter's --out at its labels folder.
    if to_project:
        if to_project == modello:
            print("[ERRORE] --to-project deve avere un nome diverso dalla sorgente.")
            return
        ptype = project_type or "yolo_segmentation"
        if ptype not in ("yolo_segmentation", "rfdetr_segmentation"):
            print(f"[ERRORE] --type non valido: {ptype} "
                  "(usa yolo_segmentation o rfdetr_segmentation).")
            return
        n_classes = len([v for v in class_values.split(",") if v.strip()]) if class_values else 1
        labels_dir = _scaffold_iseg_project(commessa, modello, to_project, ptype, n_classes)
        if labels_dir is None:
            return
        out = str(labels_dir)

    script = SCRIPTS / "mask_to_polygon.py"
    extra: list[str] = [commessa, modello]
    if out:
        extra += ["--out", out]
    if class_values:
        extra += ["--class-values", class_values]
    if min_area is not None:
        extra += ["--min-area", str(min_area)]
    if epsilon is not None:
        extra += ["--epsilon", str(epsilon)]
    rc = cli_utils.run_in_env("segmentation", script, extra)

    if to_project and rc == 0:
        print(f"\n[OK] Progetto instance-seg pronto: {commessa}/{to_project}")
        print(f"  Confronta i backend seg con:  vision compare {commessa} {to_project} "
              "--backends yolo11n-seg,rfdetr_seg_nano")


def cmd_check_dataset(commessa: str | None = None, modello: str | None = None) -> None:
    """Validate a project's dataset for its task before training.

    Reports blocking errors (missing/empty folders, malformed or out-of-range
    YOLO labels, corrupt images) and non-blocking warnings (images without
    labels, class-count mismatch, masks without an image), so a broken dataset
    is caught in seconds instead of after a wasted training run.
    """
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("Nessuna commessa selezionata.")
        return
    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")
    model_type = model.get("type")

    project_dir = DATA / commessa / modello
    cfg_path = project_dir / "config.yaml"
    config: dict = {}
    if cfg_path.exists():
        try:
            config = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            print(f"[AVVISO] config.yaml non leggibile ({exc}); proseguo senza num_classes.")

    report = dataset_check.check_dataset(model_type, project_dir, config)
    print(dataset_check.render(report, f"{commessa}/{modello} ({model_type})"))


# COCO-pretrained demo backends for the UI: backend -> (env, predictor, default variant).
_UI_DEMO_BACKENDS = {
    "yolo": ("object_detection", "object_detection/predictor.py", "yolo11n"),
    "rfdetr": ("object_detection_rfdetr", "object_detection_rfdetr/predictor.py", "nano"),
}


def _cmd_ui_demo(backend: str | None, variant: str | None, task: str, port: int) -> None:
    """Launch the UI on a COCO-pretrained model (no project/training)."""
    interactive = backend is None
    if backend is None:
        b = input("\nModello pre-addestrato (COCO):\n  [1] YOLO (default)\n  [2] RF-DETR\n"
                  "Numero [1-2, Invio = 1]: ").strip()
        backend = "rfdetr" if b == "2" else "yolo"
    if backend not in _UI_DEMO_BACKENDS:
        print(f"[ERRORE] Backend demo non valido: {backend} (usa yolo o rfdetr).")
        return
    if interactive:
        t = input("Task:\n  [1] detection (default)\n  [2] segmentation\n"
                  "Numero [1-2, Invio = 1]: ").strip()
        task = "segmentation" if t == "2" else "detection"
    if task not in ("detection", "segmentation"):
        task = "detection"
    env, predictor_rel, default_variant = _UI_DEMO_BACKENDS[backend]
    variant = variant or default_variant
    ui_app = SCRIPTS / "ui_app.py"
    print(f"\n DEMO COCO — backend: {backend} | variante: {variant} | task: {task}\n"
          f" UI: http://127.0.0.1:{port}  (Ctrl+C per fermare)\n")
    cli_utils.run_streamlit(
        env, ui_app,
        ["--predictor", str(SCRIPTS / predictor_rel), "--demo",
         "--backend", backend, "--variant", variant, "--task", task],
        port=port,
    )


def cmd_ui(commessa: str | None = None, modello: str | None = None,
           port: int = 8501, run: str | None = None, demo: bool = False,
           backend: str | None = None, variant: str | None = None,
           task: str = "detection") -> None:
    """Launch the Streamlit UI (upload an image -> visual output).

    Two modes: a trained **project** model (resolved/discovered like ``test`` /
    ``export-onnx``, exported artefact preferred: ONNX -> OpenVINO -> checkpoint;
    anomaly from its exported ONNX + metadata), or a COCO-pretrained **demo**
    (``--demo``, no project). The UI is blocking: Ctrl+C returns to the menu.
    """
    # Offer project vs COCO demo up front (interactive, when nothing is preset).
    if not demo and commessa is None and backend is None:
        choice = input("\nCosa vuoi testare nella UI?\n"
                       "  [1] un modello di un tuo progetto (default)\n"
                       "  [2] un modello pre-addestrato su COCO (demo, senza progetto)\n"
                       "Numero [1-2, Invio = 1]: ").strip()
        demo = choice == "2"
    if demo:
        _cmd_ui_demo(backend, variant, task, port)
        return

    non_interactive = modello is not None
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("Nessuna commessa selezionata.")
        return
    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")
    project_type = model.get("type")

    if project_type == "anomaly_detection":
        # Anomaly runs on the exported ONNX + metadata.json (no models/ discovery).
        model_type = project_type
        onnx = ARTIFACTS / commessa / modello / "onnx_models" / f"{modello}.onnx"
        if not onnx.exists():
            print(f"[ERRORE] ONNX anomaly non trovato: {onnx}\n"
                  "  Esporta prima il modello (train con 'optimization.export_mode: onnx').")
            return
        model_file = str(onnx)
    else:
        runs = _discover_models(commessa, modello, project_type)
        if not runs:
            print(f"[ERRORE] Nessun checkpoint trovato in artifacts/{commessa}/{modello}/models. "
                  "Allena prima un modello.")
            return
        chosen = _select_run(runs, modello, run, non_interactive) or runs[0]
        model_type = chosen["model_type"]
        # Prefer the exported artefact; RF-DETR-seg needs the checkpoint (no exported masks).
        if model_type == "rfdetr_segmentation":
            model_file = chosen["checkpoint"]
        else:
            model_file = chosen.get("onnx") or chosen.get("openvino") or chosen["checkpoint"]

    backend = backends.get_backend(model_type)
    if backend is None or backend.predictor_path is None:
        print(f"Il tipo '{model_type}' non ha una UI dedicata.")
        return
    env = backends.env_for(model_type, model.get("env"))
    ui_app = SCRIPTS / "ui_app.py"
    print(f"\n Commessa: {commessa}\n Modello: {modello}\n Tipo: {model_type}\n"
          f" Modello: {model_file}\n UI: http://127.0.0.1:{port}  (Ctrl+C per fermare)\n")
    cli_utils.run_streamlit(
        env, ui_app,
        ["--predictor", str(backend.predictor_path), "--commessa", commessa,
         "--modello", modello, "--model-file", model_file],
        port=port,
    )


def cmd_export_onnx(commessa: str | None = None, modello: str | None = None) -> None:
    """Export a trained model to ONNX via the backend's export script.

    The model is resolved in-process (``model_selector``) and the checkpoint is
    chosen with the same run discovery used by ``test``/``evaluate`` — so a
    ``compare``-produced RF-DETR run in a YOLO project is exportable too — then
    the backend's ``export.py`` is launched in its env with the checkpoint. No
    stdout handshake: the CLI knows the model type and checkpoint directly.
    """
    non_interactive = modello is not None
    if commessa is None:
        commessa = _select_commessa()
    if not commessa:
        print("Nessuna commessa selezionata.")
        return

    model = model_selector.choose_model(commessa, modello)
    if not model:
        return
    modello = model.get("model")
    project_type = model.get("type")

    project_backend = backends.get_backend(project_type)
    if project_backend is not None and project_backend.export is None:
        print(f"Il tipo '{project_type}' non ha un export ONNX dedicato.")
        if project_type == "anomaly_detection":
            print("anomalib esporta l'ONNX durante lo stage di test (onnx_models/).")
        return

    runs = _discover_models(commessa, modello, project_type)
    if not runs:
        print(f"[ERRORE] Nessun checkpoint trovato in artifacts/{commessa}/{modello}/models. "
              "Allena prima un modello.")
        return
    chosen = _select_run(runs, modello, None, non_interactive) or runs[0]
    model_type = chosen["model_type"]

    backend = backends.get_backend(model_type)
    if backend is None or backend.export_path is None:
        print(f"ERRORE: nessun export ONNX per il tipo '{model_type}'.")
        return
    env = backends.env_for(model_type, model.get("env"))
    print(f"\n Commessa: {commessa}\n Modello: {modello}\n Tipo: {model_type}\n"
          f" Checkpoint: {chosen['checkpoint']}\n")
    cli_utils.run_in_env(env, backend.export_path, [commessa, modello, chosen["checkpoint"]])


def cmd_export_openvino(commessa: str | None = None) -> None:
    """Export to OpenVINO and quantize (three-stage flow, as in the BAT)."""
    if commessa is None:
        commessa = input("Inserisci il nome della commessa (es. 1230): ").strip()
    if not commessa:
        return

    script = SCRIPTS / "openvino_export" / "export_openvino_model.py"
    modello = cli_utils.run_capture("engine", script, [commessa, "--stage", "select_modello"])
    if not modello:
        print("Selezione annullata o errore.")
        return
    modello = modello.split()[0]
    print(f"\n Commessa: {commessa}\n Modello: {modello}\n")

    result = cli_utils.run_capture(
        "openvino_env", script, [commessa, modello, "--stage", "select_and_export_openvino"]
    )
    if not result or ";" not in result:
        print("ATTENZIONE: export OpenVINO non ha restituito un percorso valido.")
        return
    ov_path, onnx_name = result.split(";", 1)
    print(f"--- Export OpenVINO completato: {ov_path}")

    # Locate a non-empty validation dataset for quantization calibration.
    val_dataset = ""
    for cand in (DATA / commessa / modello / "dataset" / "val",
                 DATA / commessa / modello / "tmp_split" / "val"):
        if cand.is_dir() and any(cand.iterdir()):
            val_dataset = str(cand)
            break

    # No calibration images → skip INT8 quantization rather than let the
    # quantizer fall back to scanning the current working directory (an empty
    # path resolves to ".", which would silently calibrate on unrelated images).
    # The FP16 IR export above already succeeded, so the model is usable.
    if not val_dataset:
        print(
            "\nATTENZIONE: nessun dataset di calibrazione trovato per "
            f"{commessa}/{modello} (cercato in 'dataset/val' e 'tmp_split/val').\n"
            "La quantizzazione INT8 richiede immagini di calibrazione reali ed "
            "e' stata saltata. L'IR OpenVINO (FP16) e' comunque pronto in:\n"
            f"  {ov_path}\n"
            "Aggiungi immagini al dataset (o esegui un auto-split) e riavvia "
            "l'export per ottenere anche il modello INT8."
        )
        return

    quant_out = ARTIFACTS / commessa / modello / "quantized_models" / onnx_name
    quant_script = SCRIPTS / "openvino_export" / "quant_openvino.py"

    # Calibrate on data preprocessed the way the model is actually fed: the
    # normalization profile is model-type metadata (see backends.Backend).
    model_type = _model_type_for(commessa, modello)
    backend = backends.get_backend(model_type) if model_type else None
    normalization = backend.calib_normalization if backend else "imagenet"

    print("\n--- Inizio Quantizzazione Modello ---")
    cli_utils.run_in_env(
        "openvino_quant", quant_script,
        ["--model", ov_path, "--val_dataset", val_dataset,
         "--output_dir", str(quant_out), "--model_name", onnx_name,
         "--normalization", normalization],
    )


def cmd_dvc_save() -> None:
    """Version dataset changes via dvc_manager.py."""
    print("Salvataggio modifiche dati con DVC...")
    cli_utils.run_in_env("engine", SCRIPTS / "dvc_manager.py", [], cwd=Path(PATHS["ai_engine_root"]))


def cmd_preprocessing() -> None:
    cli_utils.run_in_env(
        "preprocessing", SCRIPTS / "tools" / "preprocessing-tool" / "src" / "app.py", []
    )


def cmd_labeling() -> None:
    print("\n" + "=" * 47)
    print(" Scegli il tipo di labeling:")
    print("=" * 47)
    print("  1. Object Detection (labelImg)")
    print("  2. Segmentation (Mask Painter)")
    choice = input("Numero (1-2) o Invio per annullare: ").strip()
    if choice == "1":
        cli_utils.run_in_env("labelimg", SCRIPTS / "launch_labelimg.py", [])
    elif choice == "2":
        mp_dir = SCRIPTS / "tools" / "mask-painter"
        cli_utils.run_in_env("mask_painter", mp_dir / "main.py", [], cwd=mp_dir)


# ---------------------------------------------------------------------------
# New-project interactive flow (algorithm selection lives in the menu)
# ---------------------------------------------------------------------------

def _new_project_interactive() -> None:
    print("\n--- Creazione Nuovo Progetto ---")
    commessa = input("Numero della nuova commessa: ").strip()
    if not commessa:
        print("[ERRORE] Il numero della commessa non puo' essere vuoto.")
        return
    modello = input("Nome del nuovo modello: ").strip()
    if not modello:
        print("[ERRORE] Il nome del modello non puo' essere vuoto.")
        return

    print("\nScegli il tipo di algoritmo:")
    print("  1. Classification\n  2. Object_detection\n  3. Segmentation\n  4. Anomaly_detection")
    algo = input("Inserisci il numero (1-4): ").strip()
    model_type = ALGO_CHOICES.get(algo)
    if model_type == "object_detection":
        print("\nScegli il backend di Object Detection:")
        print("  1. Ultralytics (YOLO v5/v8/v11...)\n  2. RF-DETR (Roboflow, transformer)")
        od = input("Inserisci il numero (1-2): ").strip()
        if od == "2":
            model_type = "object_detection_rfdetr"
        elif od != "1":
            print("[ERRORE] Scelta object detection non valida.")
            return
    if model_type == "segmentation":
        print("\nScegli il tipo di Segmentation:")
        print("  1. Instance Segmentation PyTorch (maschere)\n"
              "  2. YOLO Segmentation Ultralytics (v8/v11-seg, label poligoni)\n"
              "  3. RF-DETR Segmentation (Roboflow, transformer, label poligoni)")
        seg = input("Inserisci il numero (1-3): ").strip()
        if seg == "2":
            model_type = "yolo_segmentation"
        elif seg == "3":
            model_type = "rfdetr_segmentation"
        elif seg != "1":
            print("[ERRORE] Scelta segmentation non valida.")
            return
    if not model_type:
        print("[ERRORE] Scelta non valida.")
        return

    cmd_new(commessa, modello, model_type)


# ---------------------------------------------------------------------------
# Command registry — single source of truth for the CLI
# ---------------------------------------------------------------------------
#
# Each command is declared once, here, with everything the two front-ends need:
# the argparse wiring (``configure``), the parsed-args dispatch (``run``), and
# the interactive menu (``menu_key``/``menu_label`` + ``handler`` for the no-arg
# call). The subparsers, the ``args.command`` dispatch AND the menu text/dispatch
# are all derived from this list, so a command is added or changed in exactly one
# place (previously the argparse block, the if/elif dispatch and MENU_ACTIONS all
# had to be kept in sync).

@dataclass(frozen=True)
class Command:
    name: str                                        # subcommand name (e.g. "train")
    help: str
    menu_key: str                                    # position in the interactive menu
    menu_label: str
    run: Callable[[argparse.Namespace], None]        # dispatch from parsed args
    handler: Callable[..., None]                      # no-arg call for the menu
    configure: Callable[[argparse.ArgumentParser], None] = lambda p: None
    menu_handler: Callable[[], None] | None = None   # overrides the no-arg menu call

    def menu_run(self) -> None:
        (self.menu_handler or self.handler)()


_PICK_HELP = "Model name from ml_pipeline.yaml; skips the interactive picker."


def _add_commessa_modello(p: argparse.ArgumentParser, modello: bool = True) -> None:
    """Add the optional ``commessa [modello]`` positionals shared by most commands."""
    p.add_argument("commessa", nargs="?")
    if modello:
        p.add_argument("modello", nargs="?", help=_PICK_HELP)


def _cfg_new(p: argparse.ArgumentParser) -> None:
    p.add_argument("commessa")
    p.add_argument("modello")
    p.add_argument("model_type", choices=create_project.ALGORITHMS)


def _cfg_train(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--no-evaluate", action="store_true",
                   help="Skip the automatic post-training evaluation.")


def _cfg_test(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--conf-thres", "--threshold", dest="conf_thres", type=float,
                   default=None, help="Confidence/threshold (0-1).")
    p.add_argument("--model-path", dest="model_file", default=None,
                   help="Checkpoint/model file; skips the interactive model selection.")
    p.add_argument("--input-size", nargs=2, type=int, metavar=("H", "W"),
                   default=None, help="Inference input size (segmentation only).")
    p.add_argument("--mode", choices=["pytorch", "onnx"], default=None,
                   help="Inference engine (segmentation only).")
    p.add_argument("--run", default=None,
                   help="Test a specific trained model under the project's models/ dir "
                        "(run name, e.g. cmp_rfdetr_nano or a substring like rfdetr_nano).")
    p.add_argument("--onnx", dest="use_onnx", action="store_true",
                   help="Test the exported ONNX model instead of the base checkpoint.")
    p.add_argument("--openvino", dest="use_openvino", action="store_true",
                   help="Test the exported OpenVINO IR (.xml) instead of the base "
                        "checkpoint (classification / RF-DETR detection).")


def _cfg_commessa_only(p: argparse.ArgumentParser) -> None:
    p.add_argument("commessa", nargs="?")


def _cfg_evaluate(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--model-path", dest="model_file", default=None,
                   help="Checkpoint to evaluate (default: newest).")
    p.add_argument("--split", default=None, help="Labelled split (default: val).")
    p.add_argument("--run", default=None,
                   help="Evaluate a specific trained model under the project's models/ dir "
                        "(run name, e.g. cmp_rfdetr_nano or a substring like rfdetr_nano).")


def _cfg_remove_model(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--keep-data", action="store_true",
                   help="Only remove the ml_pipeline entry; keep dataset and artifacts.")
    p.add_argument("--yes", dest="assume_yes", action="store_true",
                   help="Skip the confirmation prompt (for scripts).")


def _cfg_compare(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--backends", dest="backends_arg", default=None,
                   help="Comma-separated model strings: any YOLO (yolo11n, yolov8s, "
                        "yolov5m, ...) and/or rfdetr_nano|small|medium|large. "
                        "e.g. yolov5n,yolov8n,yolo11n,rfdetr_nano")
    p.add_argument("--epochs", type=int, default=None,
                   help=f"Shared epochs for a fair comparison (same for every "
                        f"backend; default: {DEFAULT_COMPARE_EPOCHS}).")


def _cfg_demo(p: argparse.ArgumentParser) -> None:
    p.add_argument("--task", choices=["detection", "segmentation"], default=None,
                   help="Object detection or instance segmentation (default: interactive).")
    p.add_argument("--backend", choices=["yolo", "rfdetr"], default=None,
                   help="Model family (default: interactive choice).")
    p.add_argument("--variant", default=None,
                   help="Model size (yolo11n... / nano|small|medium|large).")
    p.add_argument("--images", default=None, help="Directory of input images.")
    p.add_argument("--output", default=None, help="Output directory (default: artifacts/_demo/...).")
    p.add_argument("--conf", type=float, default=None, help="Confidence threshold (0-1).")


def _cfg_ui(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--port", type=int, default=8501, help="Streamlit port (default: 8501).")
    p.add_argument("--run", default=None,
                   help="Use a specific trained run (name or substring, e.g. rfdetr_nano).")
    p.add_argument("--demo", action="store_true",
                   help="Demo mode: a COCO-pretrained model, no project/training.")
    p.add_argument("--backend", choices=["yolo", "rfdetr"], default=None,
                   help="Demo backend (with --demo).")
    p.add_argument("--variant", default=None,
                   help="Demo model size (with --demo): yolo11n... / nano|small|medium|large.")
    p.add_argument("--task", choices=["detection", "segmentation"], default="detection",
                   help="Demo task (with --demo); default detection.")


def _cfg_convert_masks(p: argparse.ArgumentParser) -> None:
    _add_commessa_modello(p)
    p.add_argument("--out", default=None,
                   help="Output labels dir (default: <project>/dataset/labels).")
    p.add_argument("--class-values", dest="class_values", default=None,
                   help="Comma-separated mask pixel values -> classes 0,1,... "
                        "(multi-class). Default: binary (non-zero -> class 0).")
    p.add_argument("--min-area", dest="min_area", type=float, default=None,
                   help="Drop components smaller than this many pixels (default: 10).")
    p.add_argument("--epsilon", type=float, default=None,
                   help="Polygon simplification, fraction of perimeter (0 = off).")
    p.add_argument("--to-project", dest="to_project", default=None,
                   help="One-shot: scaffold a new instance-seg project with this "
                        "name, copy images and write labels into it (ready to train/compare).")
    p.add_argument("--type", dest="project_type", default=None,
                   choices=["yolo_segmentation", "rfdetr_segmentation"],
                   help="Type of the --to-project project (default: yolo_segmentation).")


COMMANDS: list[Command] = [
    Command("new", "Scaffold a new project", "1", "Crea Nuovo Progetto",
            run=lambda a: cmd_new(a.commessa, a.modello, a.model_type),
            handler=cmd_new, configure=_cfg_new,
            menu_handler=_new_project_interactive),
    Command("preprocessing", "Launch the preprocessing tool", "2", "Preprocessing immagini",
            run=lambda a: cmd_preprocessing(), handler=cmd_preprocessing),
    Command("train", "Train a model", "3", "Train",
            run=lambda a: cmd_train(a.commessa, a.modello, evaluate_after=not a.no_evaluate),
            handler=cmd_train, configure=_cfg_train),
    Command("test", "Run inference/testing", "4", "Test",
            run=lambda a: cmd_test(a.commessa, a.modello, conf_thres=a.conf_thres,
                                   model_file=a.model_file, input_size=a.input_size, mode=a.mode,
                                   run=a.run, use_onnx=a.use_onnx, use_openvino=a.use_openvino),
            handler=cmd_test, configure=_cfg_test),
    Command("labeling", "Launch a labeling tool", "5", "Labeling dei dati",
            run=lambda a: cmd_labeling(), handler=cmd_labeling),
    Command("export-onnx", "Export a model to ONNX", "6", "Esporta Modello in ONNX",
            run=lambda a: cmd_export_onnx(a.commessa, a.modello),
            handler=cmd_export_onnx, configure=_add_commessa_modello),
    Command("export-openvino", "Export a model to OpenVINO + quantize", "7",
            "Esporta Modello in Formato Openvino",
            run=lambda a: cmd_export_openvino(a.commessa),
            handler=cmd_export_openvino, configure=_cfg_commessa_only),
    Command("dvc-save", "Version dataset changes with DVC", "8", "Salva Modifiche Dati (DVC)",
            run=lambda a: cmd_dvc_save(), handler=cmd_dvc_save),
    Command("export-dataset", "Export a YOLO dataset to COCO", "9", "Esporta Dataset in COCO",
            run=lambda a: cmd_export_dataset(a.commessa, a.modello),
            handler=cmd_export_dataset, configure=_add_commessa_modello),
    Command("evaluate", "Quantitative metrics on a labelled split", "10",
            "Valuta Modello (metriche)",
            run=lambda a: cmd_evaluate(a.commessa, a.modello, model_file=a.model_file,
                                       split=a.split, run=a.run),
            handler=cmd_evaluate, configure=_cfg_evaluate),
    Command("demo", "Run a COCO-pretrained model on a folder of images", "11",
            "Demo Modello Pre-addestrato (COCO)",
            run=lambda a: cmd_demo(images=a.images, backend=a.backend, variant=a.variant,
                                   output=a.output, conf=a.conf, task=a.task),
            handler=cmd_demo, configure=_cfg_demo),
    Command("compare", "Train and compare backends on the same dataset", "12",
            "Confronta Backend (compare: allena in sequenza + confronta)",
            run=lambda a: cmd_compare(a.commessa, a.modello, backends_arg=a.backends_arg,
                                      epochs=a.epochs),
            handler=cmd_compare, configure=_cfg_compare),
    Command("convert-masks",
            "Convert semantic-seg raster masks to YOLO-seg polygon labels", "13",
            "Maschere -> Poligoni YOLO-seg (convert-masks)",
            run=lambda a: cmd_convert_masks(a.commessa, a.modello, out=a.out,
                                            class_values=a.class_values, min_area=a.min_area,
                                            epsilon=a.epsilon, to_project=a.to_project,
                                            project_type=a.project_type),
            handler=cmd_convert_masks, configure=_cfg_convert_masks),
    Command("remove-model", "Remove a model from a project (ml_pipeline + files)", "14",
            "Rimuovi Modello da Progetto",
            run=lambda a: cmd_remove_model(a.commessa, a.modello,
                                           keep_data=a.keep_data, assume_yes=a.assume_yes),
            handler=cmd_remove_model, configure=_cfg_remove_model),
    Command("check-dataset", "Validate a project's dataset before training", "15",
            "Verifica Dataset (health check)",
            run=lambda a: cmd_check_dataset(a.commessa, a.modello),
            handler=cmd_check_dataset, configure=_add_commessa_modello),
    Command("ui", "Streamlit GUI: test a trained model or a COCO demo on an image", "16",
            "Interfaccia grafica: prova un modello su un'immagine (Streamlit)",
            run=lambda a: cmd_ui(a.commessa, a.modello, port=a.port, run=a.run,
                                 demo=a.demo, backend=a.backend, variant=a.variant, task=a.task),
            handler=cmd_ui, configure=_cfg_ui),
]

COMMANDS_BY_NAME = {c.name: c for c in COMMANDS}
_MENU_COMMANDS = sorted(COMMANDS, key=lambda c: int(c.menu_key))
COMMANDS_BY_MENU = {c.menu_key: c for c in COMMANDS}


# ---------------------------------------------------------------------------
# Menu loop
# ---------------------------------------------------------------------------

def _render_menu() -> str:
    bar = "=" * 47
    lines = ["", bar, " Scegli un task da eseguire:", bar]
    lines += [f" {YELLOW}{c.menu_key}. {c.menu_label}{RESET}" for c in _MENU_COMMANDS]
    lines.append(f" {YELLOW}0. Esci{RESET}")
    lines.append(bar)
    return "\n".join(lines)


def menu_loop() -> None:
    max_key = max(int(c.menu_key) for c in COMMANDS)
    while True:
        _print_banner()
        print(_render_menu())
        try:
            choice = input(f"Digita il numero dell'opzione (0-{max_key}): ").strip()
        except EOFError:
            print("\nScript terminato.")
            return
        if choice == "0":
            print("Script terminato.")
            return
        command = COMMANDS_BY_MENU.get(choice)
        if command is None:
            print("Scelta non valida. Riprova.")
            _pause()
            continue
        try:
            command.menu_run()
        except (KeyboardInterrupt, EOFError):
            print("\nOperazione annullata.")
        _pause()


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with one subparser per registered command."""
    parser = argparse.ArgumentParser(prog="vision", description="Vision CLI launcher.")
    sub = parser.add_subparsers(dest="command")
    for command in COMMANDS:
        command.configure(sub.add_parser(command.name, help=command.help))
    return parser


def main() -> int:
    if not cli_utils.check_uv():
        print("ERRORE: 'uv' non e' installato o non e' nel PATH.\n"
              "Installa uv da https://docs.astral.sh/uv/ e riprova.", file=sys.stderr)
        return 1

    # Expose the orchestration env's Scripts dir (dvc, ...) on PATH for subprocesses.
    os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")

    args = build_parser().parse_args()
    command = COMMANDS_BY_NAME.get(args.command)
    if command is None:
        menu_loop()
    else:
        command.run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
