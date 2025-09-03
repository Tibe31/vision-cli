import subprocess
import sys
import os
from pathlib import Path

def run_command(command, cwd=None):
    """ Esegue un comando (opzionalmente in cwd) e stampa output/errori, ritornando True se ha successo. """
    print(f"> Eseguo: {' '.join(command)}")
    try:
        process = subprocess.run(command, check=True, capture_output=True, text=True, cwd=cwd)
        if process.stdout:
            print(process.stdout)
        if process.stderr:
            print(f"[STDERR] {process.stderr}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERRORE] Il comando ha fallito con codice {e.returncode}")
        print(f"--- STDOUT ---\n{e.stdout}")
        print(f"--- STDERR ---\n{e.stderr}")
        return False

def dvc_commit_workflow():
    """ Gestisce il workflow interattivo per salvare le modifiche in DVC e Git. """
    print("--- Workflow di Salvataggio Dati con DVC ---")
    
    try:
        commessa = input("Inserisci il numero della commessa da salvare (es. 1230): ")
        if not commessa.strip():
            print("Nome commessa non valido. Operazione annullata.")
            return
    except KeyboardInterrupt:
        print("\nOperazione annullata.")
        return

    # Costruisci path assoluto verso ai-data/data/<commessa>
    project_root = Path(__file__).resolve().parents[2]
    repo_root = project_root / "ai-data"  # esegui DVC/Git dentro ai-data
    target_path = repo_root / "data" / commessa
    dvc_file_path = target_path.with_suffix(".dvc")
    gitignore_path = target_path.parent / ".gitignore"

    if not target_path.exists():
        print(f"[ERRORE] La cartella della commessa non esiste: {target_path}")
        return

    print(f"\nControllo lo stato di DVC e Git per '{target_path}'...")
    run_command(["dvc", "status", str(target_path)], cwd=repo_root)
    run_command(["git", "status"], cwd=repo_root)

    try:
        choice = input("\nSono state rilevate delle modifiche. Vuoi procedere e salvarle? (s/n): ").lower()
        if choice != 's':
            print("Operazione annullata.")
            return
    except KeyboardInterrupt:
        print("\nOperazione annullata.")
        return

    try:
        commit_message = input("Inserisci un messaggio di commit per Git (es. 'Aggiornate immagini commessa 1230'): ")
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

    # Usiamo -f (force) e aggiungiamo esplicitamente anche il .gitignore
    if not run_command(["git", "add", "-f", str(dvc_file_path), str(gitignore_path)], cwd=repo_root):
        print(f"Salvataggio fallito durante 'git add'. Assicurarsi che i file esistano.")
        return

    if not run_command(["git", "commit", "-m", commit_message], cwd=repo_root):
        print("Salvataggio fallito durante 'git commit'.")
        return
    
    if not run_command(["git", "push"], cwd=repo_root):
        print("Salvataggio fallito durante 'git push'.")
        return

    print("\n--- Salvataggio DVC e Git completato con successo! ---")

if __name__ == "__main__":
    expected_cwd = Path(__file__).resolve().parents[1]
    if Path.cwd() != expected_cwd:
        print(f"[ERRORE] Questo script deve essere eseguito dalla cartella root del progetto: {expected_cwd}")
        sys.exit(1)
    
    dvc_commit_workflow()
