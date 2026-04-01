"""Interactive model selector for Windows batch environments.

Reads ``ml_pipeline.yaml`` for a given *commessa*, shows an interactive
selection menu on stderr, and prints the result as Windows ``SET`` commands
to stdout so the calling BAT script can capture them with ``FOR /F``.

Output format (stdout)::

    set "modello=st1"
    set "model_type=anomaly_detection"
    set "model_env=anomaly_detection"

Usage::

    python parse_yaml.py <commessa>
"""

import os
import sys
import yaml

from config_paths import PATHS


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
        with open(yaml_path, 'r') as f:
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

    except (IOError, yaml.YAMLError) as exc:
        sys.stderr.write(f"ERRORE: Impossibile leggere ml_pipeline.yaml: {exc}\n")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        select_model_from_yaml(sys.argv[1])
    else:
        sys.exit(1)
