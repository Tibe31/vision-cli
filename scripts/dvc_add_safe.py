import os
import sys
import subprocess

def safe_dvc_add(target_dir):
    """
    Runs 'dvc add' and manually manages the .gitignore file to prevent overwriting.
    Assumes it is being run from the root of the dvc repository ('arche-data').
    """
    gitignore_path = os.path.join('data', '.gitignore')
    new_entry = f'/{os.path.basename(target_dir)}'

    # 1. Read existing .gitignore content
    existing_content = []
    if os.path.exists(gitignore_path):
        try:
            with open(gitignore_path, 'r') as f:
                existing_content = [line.strip() for line in f if line.strip()]
        except IOError as e:
            print(f"[ERRORE] Impossibile leggere .gitignore: {e}", file=sys.stderr)
            sys.exit(1)
            return

    # 2. Run the dvc add command
    try:
        print(f"Esecuzione di 'dvc add {target_dir}'...")
        subprocess.run(['dvc', 'add', target_dir], check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"[ERRORE] Il comando 'dvc add' e' fallito.", file=sys.stderr)
        print(e.stderr, file=sys.stderr)
        sys.exit(1)
        return

    # 3. Write back the original content and append the new entry if it's not there
    try:
        final_content = set(existing_content)
        final_content.add(new_entry)
        
        with open(gitignore_path, 'w') as f:
            # Scrivi le voci ordinate per coerenza
            for entry in sorted(list(final_content)):
                f.write(f"{entry}\n")
        print(f"[INFO] .gitignore gestito in modo sicuro. Aggiunta voce: {new_entry}")
    except IOError as e:
        print(f"[ERRORE] Impossibile scrivere su .gitignore: {e}", file=sys.stderr)
        sys.exit(1)
        return

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python dvc_add_safe.py <target_directory>", file=sys.stderr)
        sys.exit(1)
    
    target = sys.argv[1]
    safe_dvc_add(target)
