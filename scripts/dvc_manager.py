import subprocess
import sys
import os
from pathlib import Path
import msvcrt

def run_command(command, cwd=None):
    """ Esegue un comando (opzionalmente in cwd) e stampa output/errori, ritornando True se ha successo. """
    print("> Eseguo: {}".format(' '.join(command)))
    try:
        process = subprocess.run(command, check=True, capture_output=True, text=True, cwd=cwd)
        if process.stdout:
            print("--- STDOUT ---")
            print(process.stdout)
        if process.stderr:
            print("--- STDERR ---")
            print(process.stderr)
        return True
    except subprocess.CalledProcessError as e:
        no_dvc_changes = e.stderr and "No changes to track" in e.stderr
        no_git_changes = e.stdout and "nothing to commit" in e.stdout
        if no_dvc_changes or no_git_changes:
            print("Nessuna modifica rilevata, loperazione è considerata riuscita.")
            if e.stdout:
                print(e.stdout)
            return True
        print("[ERRORE] Il comando ha fallito con codice {}".format(e.returncode))
        print("--- STDOUT (from error) ---")
        print(e.stdout)
        print("--- STDERR (from error) ---")
        print(e.stderr)
        return False

def dvc_commit_workflow(_path_exists_func=None):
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
    project_root = Path(__file__).resolve().parents[2]
    repo_root = project_root / "ai-data"
    target_path = repo_root / "data" / commessa
    dvc_file_path = target_path.with_suffix(".dvc")
    gitignore_path = target_path.parent / ".gitignore"

    # Usa la funzione iniettata per il test o la funzione di default
    path_exists = _path_exists_func or (lambda p: p.exists())

    if not path_exists(target_path):
        print("[ERRORE] La cartella della commessa non esiste: {}".format(target_path))
        return
    
    print("\nControllo lo stato di DVC e Git per '{}'...".format(target_path))

    # Esegui i comandi di status catturando l'output
    dvc_status_proc = subprocess.run(["dvc", "status", str(target_path)], cwd=repo_root, capture_output=True, text=True)
    print(dvc_status_proc.stdout)
    if dvc_status_proc.stderr:
        print(dvc_status_proc.stderr)

    git_status_proc = subprocess.run(["git", "status"], cwd=repo_root, capture_output=True, text=True)
    print(git_status_proc.stdout)
    if git_status_proc.stderr:
        print(git_status_proc.stderr)

    # Controlla se ci sono modifiche
    dvc_is_clean = "Data and pipelines are up to date." in dvc_status_proc.stdout
    # Per git, controlliamo anche che non ci siano file "untracked"
    git_is_clean = ("nothing to commit, working tree clean" in git_status_proc.stdout) and ("untracked files present" not in git_status_proc.stdout)

    if dvc_is_clean and git_is_clean:
        print("\n--- Tutto aggiornato. Nessuna modifica da salvare. ---")
        print("Premi un tasto per tornare al menu principale...")
        msvcrt.getch()
        return # Esce dalla funzione

    # Se siamo qui, ci sono modifiche. Chiedi all'utente di procedere.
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
    if not run_command(["git", "add", "-f", str(dvc_file_path), str(gitignore_path)], cwd=repo_root):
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
    expected_cwd = Path(__file__).resolve().parents[1]
    if Path.cwd() != expected_cwd:
        print("[ERRORE] Questo script deve essere eseguito dalla cartella root del progetto: {}".format(expected_cwd))
        sys.exit(1)
    dvc_commit_workflow()
