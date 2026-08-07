"""Model selector for the Vision CLI.

Reads a *project*'s ``ml_pipeline.yaml`` and returns the chosen model entry.
The CLI imports :func:`choose_model` in-process (interactive picker, or by-name
resolution when a model is passed on the command line).
"""

import os
from typing import Optional

import yaml
from config_paths import PATHS


def choose_model(commessa: str, modello: Optional[str] = None) -> Optional[dict]:
    """Pick a model entry from a project's ``ml_pipeline.yaml``.

    With ``modello`` the entry is selected **by name without prompting** (the
    non-interactive path used when the CLI is invoked as
    ``vision train <commessa> <modello>``); otherwise the selection is
    interactive. Returns the selected model dict (with at least ``model``,
    ``type`` and optionally ``env`` keys), or ``None`` if the file is
    missing/empty, the name is unknown, or the user cancels.
    """
    yaml_path = os.path.join(PATHS["data"], commessa, "ml_pipeline.yaml")
    if not os.path.exists(yaml_path):
        print(f"ERROR: ml_pipeline.yaml not found for project '{commessa}'.")
        return None

    try:
        with open(yaml_path) as f:
            config = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as exc:
        print(f"ERROR: cannot read ml_pipeline.yaml: {exc}")
        return None

    models = config.get("models", [])
    if not models:
        print(f"No model found in ml_pipeline.yaml for project '{commessa}'.")
        return None

    if modello is not None:
        for entry in models:
            if entry.get("model") == modello:
                return entry
        known = ", ".join(str(m.get("model", "N/A")) for m in models)
        print(f"ERROR: model '{modello}' not found in ml_pipeline.yaml "
              f"(available: {known}).")
        return None

    if len(models) == 1:
        only = models[0]
        print(f"Single model found, selected automatically: {only.get('model', 'N/A')}")
        return only

    separator = "=" * 47
    print(separator)
    print("Available models - pick one:")
    print(separator)
    for i, m in enumerate(models):
        print(f"  [{i + 1}] {m.get('model', 'N/A')} - [{m.get('type', 'N/A')}]")
    print(separator)

    while True:
        try:
            choice_str = input(f"Enter the number (1-{len(models)}) or press Enter to cancel: ").strip()
            if not choice_str:
                print("Selection cancelled.")
                return None
            choice = int(choice_str)
            if 1 <= choice <= len(models):
                return models[choice - 1]
            print(f"Invalid number. Enter a number between 1 and {len(models)}.")
        except ValueError:
            print("Invalid input. Enter a number.")
        except (KeyboardInterrupt, EOFError):
            print("\nSelection cancelled.")
            return None
