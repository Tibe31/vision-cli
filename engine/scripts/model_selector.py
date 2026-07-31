"""Model selector for the Vision CLI.

Reads a *commessa*'s ``ml_pipeline.yaml`` and returns the chosen model entry.
The CLI imports :func:`choose_model` in-process (interactive picker, or by-name
resolution when a model is passed on the command line).
"""

import os
from typing import Optional

import yaml
from config_paths import PATHS


def choose_model(commessa: str, modello: Optional[str] = None) -> Optional[dict]:
    """Pick a model entry from a commessa's ``ml_pipeline.yaml``.

    With ``modello`` the entry is selected **by name without prompting** (the
    non-interactive path used when the CLI is invoked as
    ``vision train <commessa> <modello>``); otherwise the selection is
    interactive. Returns the selected model dict (with at least ``model``,
    ``type`` and optionally ``env`` keys), or ``None`` if the file is
    missing/empty, the name is unknown, or the user cancels.
    """
    yaml_path = os.path.join(PATHS["data"], commessa, "ml_pipeline.yaml")
    if not os.path.exists(yaml_path):
        print(f"ERRORE: ml_pipeline.yaml non trovato per la commessa '{commessa}'.")
        return None

    try:
        with open(yaml_path) as f:
            config = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as exc:
        print(f"ERRORE: impossibile leggere ml_pipeline.yaml: {exc}")
        return None

    models = config.get("models", [])
    if not models:
        print(f"Nessun modello trovato in ml_pipeline.yaml per la commessa '{commessa}'.")
        return None

    if modello is not None:
        for entry in models:
            if entry.get("model") == modello:
                return entry
        known = ", ".join(str(m.get("model", "N/A")) for m in models)
        print(f"ERRORE: modello '{modello}' non trovato in ml_pipeline.yaml "
              f"(disponibili: {known}).")
        return None

    if len(models) == 1:
        only = models[0]
        print(f"Trovato un singolo modello, selezionato automaticamente: {only.get('model', 'N/A')}")
        return only

    separator = "=" * 47
    print(separator)
    print("Modelli disponibili. Scegli quale usare:")
    print(separator)
    for i, m in enumerate(models):
        print(f"  [{i + 1}] {m.get('model', 'N/A')} - [{m.get('type', 'N/A')}]")
    print(separator)

    while True:
        try:
            choice_str = input(f"Inserisci il numero (1-{len(models)}) o premi Invio per annullare: ").strip()
            if not choice_str:
                print("Selezione annullata.")
                return None
            choice = int(choice_str)
            if 1 <= choice <= len(models):
                return models[choice - 1]
            print(f"Numero non valido. Inserisci un numero tra 1 e {len(models)}.")
        except ValueError:
            print("Input non valido. Inserisci un numero.")
        except (KeyboardInterrupt, EOFError):
            print("\nSelezione annullata.")
            return None
