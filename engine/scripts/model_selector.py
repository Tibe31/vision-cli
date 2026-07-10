"""Interactive model selector.

Reads ``ml_pipeline.yaml`` for a given *commessa* and shows an interactive
selection menu. The CLI imports :func:`choose_model` in-process; the legacy
script mode prints the result as Windows ``SET`` commands to stdout.

Usage::

    python model_selector.py <commessa>
"""

import os
import sys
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


def select_model_from_yaml(commessa: str) -> None:
    """Parse ``ml_pipeline.yaml`` and interactively select a model.

    Prints prompts and errors to stderr so they do not interfere with the
    stdout stream consumed by the caller BAT script.

    Args:
        commessa: Project number string (e.g. ``"1230"``).
    """
    yaml_path = os.path.join(PATHS["data"], commessa, "ml_pipeline.yaml")

    if not os.path.exists(yaml_path):
        sys.stderr.write(
            f"ERRORE: File ml_pipeline.yaml non trovato per la commessa '{commessa}'.\n"
        )
        return

    try:
        with open(yaml_path) as f:
            config = yaml.safe_load(f)

        models = config.get('models', [])
        if not models:
            sys.stderr.write(
                f"Nessun modello trovato in ml_pipeline.yaml per la commessa '{commessa}'.\n"
            )
            return

        selected_model = None
        if len(models) == 1:
            selected_model = models[0]
            sys.stderr.write(
                f"Trovato un singolo modello, selezionato automaticamente: "
                f"{selected_model.get('model', 'N/A')}\n"
            )
        else:
            separator = "=" * 47
            sys.stderr.write(f"\n{separator}\n")
            sys.stderr.write("Modelli disponibili. Scegli quale usare:\n")
            sys.stderr.write(f"{separator}\n")
            for i, model_config in enumerate(models):
                model_name = model_config.get('model', 'N/A')
                model_type = model_config.get('type', 'N/A')
                sys.stderr.write(f"  [{i + 1}] {model_name} - [{model_type}]\n")
            sys.stderr.write(f"{separator}\n")

            while True:
                try:
                    sys.stderr.write(
                        f"Inserisci il numero (1-{len(models)}) o premi Invio per annullare: "
                    )
                    sys.stderr.flush()
                    choice_str = sys.stdin.readline().strip()
                    if not choice_str:
                        print("\nSelezione annullata.")
                        return
                    choice = int(choice_str)
                    if 1 <= choice <= len(models):
                        selected_model = models[choice - 1]
                        break
                    else:
                        sys.stderr.write(
                            f"Numero non valido. Inserisci un numero tra 1 e {len(models)}.\n"
                        )
                except ValueError:
                    sys.stderr.write("Input non valido. Inserisci un numero.\n")
                except (KeyboardInterrupt, EOFError):
                    print("\nSelezione annullata.")
                    return

        if selected_model:
            print(f'set "modello={selected_model.get("model", "")}"')
            print(f'set "model_type={selected_model.get("type", "")}"')
            print(f'set "model_env={selected_model.get("env", "")}"')

    except (OSError, yaml.YAMLError) as exc:
        sys.stderr.write(f"ERRORE: Impossibile leggere ml_pipeline.yaml: {exc}\n")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        select_model_from_yaml(sys.argv[1])
    else:
        sys.exit(1)
