import os
import shutil
import subprocess
import sys


def safe_dvc_add(target_dir):
    """
    Runs 'dvc add' and manually manages the .gitignore file to prevent overwriting.
    Must be run from the root of the DVC repository ('data').
    """
    # DVC writes the ignore entry in the .gitignore *next to* the added folder;
    # derive that path from the target instead of hardcoding a CWD-relative one.
    gitignore_path = os.path.join(os.path.dirname(os.path.abspath(target_dir)), '.gitignore')
    new_entry = f'/{os.path.basename(os.path.normpath(target_dir))}'

    # 1. Read existing .gitignore content
    existing_content = []
    if os.path.exists(gitignore_path):
        try:
            with open(gitignore_path) as f:
                existing_content = [line.strip() for line in f if line.strip()]
        except OSError as e:
            print(f"[ERROR] Could not read .gitignore: {e}", file=sys.stderr)
            sys.exit(1)

    # 2. Run the dvc add command
    if shutil.which('dvc') is None:
        print("[ERROR] 'dvc' not found on PATH. Install DVC or run through the CLI "
              "(vision.bat), which sets PATH automatically.", file=sys.stderr)
        sys.exit(1)
    try:
        print(f"Running 'dvc add {target_dir}'...")
        subprocess.run(['dvc', 'add', target_dir], check=True, capture_output=True, text=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print("[ERROR] The 'dvc add' command failed.", file=sys.stderr)
        print(getattr(e, 'stderr', str(e)), file=sys.stderr)
        sys.exit(1)

    # 3. Write back the original content and append the new entry if it's not there
    try:
        final_content = set(existing_content)
        final_content.add(new_entry)

        with open(gitignore_path, 'w') as f:
            # Scrivi le voci ordinate per coerenza
            for entry in sorted(final_content):
                f.write(f"{entry}\n")
        print(f"[INFO] .gitignore handled safely. Entry added: {new_entry}")
    except OSError as e:
        print(f"[ERROR] Could not write .gitignore: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python dvc_add_safe.py <target_directory>", file=sys.stderr)
        sys.exit(1)

    target = sys.argv[1]
    safe_dvc_add(target)
