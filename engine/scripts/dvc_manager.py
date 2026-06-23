"""DVC + Git commit workflow helper.

Provides an interactive terminal workflow for versioning a project dataset
with DVC and committing the resulting pointer files to Git.

Must be executed from the ``logos-engine`` root directory::

    cd path/to/logos-engine
    conda activate dvc
    python scripts/dvc_manager.py
"""

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config_paths import PATHS

logger = logging.getLogger(__name__)


def run_command(command: list[str], cwd: Optional[Path] = None) -> bool:
    """Execute a shell command and stream its output to stdout.

    Treats "no changes" responses from DVC and Git as successful outcomes
    rather than errors.

    Args:
        command: Command and arguments as a list of strings.
        cwd: Working directory for the subprocess. Defaults to the current
            working directory.

    Returns:
        ``True`` if the command succeeded (or reported no changes),
        ``False`` otherwise.
    """
    print(f"> Eseguo: {' '.join(command)}")
    try:
        process = subprocess.run(
            command, check=True, capture_output=True, text=True, cwd=cwd
        )
        if process.stdout:
            print("--- STDOUT ---")
            print(process.stdout)
        if process.stderr:
            print("--- STDERR ---")
            print(process.stderr)
        return True
    except subprocess.CalledProcessError as exc:
        no_dvc_changes = exc.stderr and "No changes to track" in exc.stderr
        no_git_changes = exc.stdout and "nothing to commit" in exc.stdout
        if no_dvc_changes or no_git_changes:
            print("Nessuna modifica rilevata, l'operazione è considerata riuscita.")
            if exc.stdout:
                print(exc.stdout)
            return True
        print(f"[ERRORE] Il comando ha fallito con codice {exc.returncode}")
        print("--- STDOUT (from error) ---")
        print(exc.stdout)
        print("--- STDERR (from error) ---")
        print(exc.stderr)
        return False


def dvc_commit_workflow(
    _path_exists_func: Optional[Callable[[Path], bool]] = None,
) -> None:
    """Interactive workflow for saving dataset changes with DVC and Git.

    Guides the user through ``dvc add``, ``dvc push``, ``git add``,
    ``git commit``, and ``git push`` for a given *commessa* folder inside
    the configured ``ai_data_root``.

    Args:
        _path_exists_func: Optional path-existence predicate injected for
            unit testing.  Defaults to ``Path.exists``.
    """
    print("--- Workflow di Salvataggio Dati con DVC ---")
    try:
        commessa = input("Inserisci il numero della commessa da salvare (es. 1230): ")
        if not commessa.strip():
            print("Nome commessa non valido. Operazione annullata.")
            return
    except KeyboardInterrupt:
        print("\nOperazione annullata.")
        return

    repo_root = Path(PATHS["ai_data_root"])
    target_path = repo_root / "data" / commessa
    dvc_file_path = target_path.with_suffix(".dvc")
    gitignore_path = target_path.parent / ".gitignore"

    path_exists: Callable[[Path], bool] = _path_exists_func or (lambda p: p.exists())

    if not path_exists(target_path):
        print(f"[ERRORE] La cartella della commessa non esiste: {target_path}")
        return

    print(f"\nControllo lo stato di DVC e Git per '{target_path}'...")

    dvc_status_proc = subprocess.run(
        ["dvc", "status", str(target_path)],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    print(dvc_status_proc.stdout)
    if dvc_status_proc.stderr:
        print(dvc_status_proc.stderr)

    git_status_proc = subprocess.run(
        ["git", "status"], cwd=repo_root, capture_output=True, text=True
    )
    print(git_status_proc.stdout)
    if git_status_proc.stderr:
        print(git_status_proc.stderr)

    dvc_is_clean = "Data and pipelines are up to date." in dvc_status_proc.stdout
    git_is_clean = (
        "nothing to commit, working tree clean" in git_status_proc.stdout
        and "untracked files present" not in git_status_proc.stdout
    )

    if dvc_is_clean and git_is_clean:
        print("\n--- Tutto aggiornato. Nessuna modifica da salvare. ---")
        return

    try:
        choice = input(
            "\nSono state rilevate delle modifiche. Vuoi procedere e salvarle? (s/n): "
        ).lower()
        if choice != 's':
            print("Operazione annullata.")
            return
    except KeyboardInterrupt:
        print("\nOperazione annullata.")
        return

    try:
        commit_message = input(
            "Inserisci un messaggio di commit per Git "
            "(es. 'Aggiornate immagini commessa 1230'): "
        )
        if not commit_message.strip():
            print("Messaggio di commit non valido. Operazione annullata.")
            return
    except KeyboardInterrupt:
        print("\nOperazione annullata.")
        return

    print("\nInizio la sequenza di salvataggio...")
    if not run_command(["dvc", "add", str(target_path)], cwd=repo_root):
        print("Salvataggio fallito durante 'dvc add'.")
        return
    if not run_command(["dvc", "push", str(target_path)], cwd=repo_root):
        print("Salvataggio fallito durante 'dvc push'.")
        return
    if not run_command(
        ["git", "add", "-f", str(dvc_file_path), str(gitignore_path)], cwd=repo_root
    ):
        print("Salvataggio fallito durante 'git add'. Assicurarsi che i file esistano.")
        return
    if not run_command(["git", "commit", "-m", commit_message], cwd=repo_root):
        print("Salvataggio fallito durante 'git commit'.")
        return
    if not run_command(["git", "push"], cwd=repo_root):
        print("Salvataggio fallito durante 'git push'.")
        return

    print("\n--- Salvataggio DVC e Git completato con successo! ---")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    expected_cwd = Path(__file__).resolve().parents[1]
    if Path.cwd() != expected_cwd:
        print(
            f"[ERRORE] Questo script deve essere eseguito dalla cartella root del progetto: "
            f"{expected_cwd}"
        )
        sys.exit(1)
    dvc_commit_workflow()
