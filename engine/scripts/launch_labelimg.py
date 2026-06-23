
import os
import subprocess
from pathlib import Path
import sys


def _resolve_labelimg() -> str:
    """Return the labelImg console executable inside the active venv.

    Falls back to the bare command name if not found. Needed because the uv
    ``.venv\\Scripts`` directory is not on PATH when this script is launched
    via the venv interpreter.
    """
    exe = os.path.join(os.path.dirname(sys.executable), "labelImg.exe")
    return exe if os.path.exists(exe) else "labelimg"


def get_project_list(base_path):
    """Gets the list of project directories."""
    return [d.name for d in Path(base_path).iterdir() if d.is_dir()]

def generate_classes_txt_recursive(base_dir):
    """
    Scans for all unique classes in .txt files recursively and then
    creates a classes.txt file in every subdirectory that contains .txt files.
    """
    all_classes = set()
    subdirs_with_txt = set()

    # First pass: find all unique classes and all subdirectories with .txt files
    for txt_file in base_dir.rglob("*.txt"):
        if txt_file.name == "classes.txt":
            continue
        
        subdirs_with_txt.add(txt_file.parent)
        
        with open(txt_file, "r") as f:
            for line in f:
                try:
                    class_id = int(line.split()[0])
                    all_classes.add(class_id)
                except (ValueError, IndexError):
                    print(f"Skipping invalid line in {txt_file.name}: {line.strip()}")

    if not all_classes:
        print("No classes found in any .txt files. No classes.txt files will be generated.")
        return

    sorted_classes = sorted(list(all_classes))
    
    print(f"Found unique classes: {sorted_classes}")

    # Second pass: create classes.txt in each relevant subdirectory
    for subdir in subdirs_with_txt:
        classes_txt_path = subdir / "classes.txt"
        with open(classes_txt_path, "w") as f:
            for class_id in sorted_classes:
                f.write(f"{class_id}\n")
        print(f"Generated classes.txt at: {classes_txt_path}")


def main():
    """Main function to launch the labeling tool."""
    from config_paths import PATHS
    original_cwd = os.getcwd()
    try:
        data_path = Path(PATHS["data"])
        artifacts_path = Path(PATHS["artifacts"])

        projects = get_project_list(data_path)
        if not projects:
            print("No projects found.")
            # Still allow to open a generic folder
            projects = []


        print("Available projects:")
        print("  0. Apri cartella generica")
        for i, project in enumerate(projects):
            print(f"  {i+1}. {project}")

        try:
            choice = int(input("Select an option: "))
            if not 0 <= choice <= len(projects):
                print("Invalid selection.")
                return
        except ValueError:
            print("Invalid input.")
            return
        
        if choice == 0:
            # Launch labelimg without changing directory
            print("\nLaunching labelImg for generic folder...")
            try:
                subprocess.run([_resolve_labelimg()], check=True)
            except FileNotFoundError:
                print("Error: 'labelimg' command not found.")
                print("Please ensure the 'labelimg' uv environment is provisioned (uv sync --project engine/envs/labelimg).")
            except subprocess.CalledProcessError as e:
                print(f"An error occurred while running labelimg: {e}")
            except Exception as e:
                print(f"An unexpected error occurred: {e}")
            return # Exit after launching labelimg

        # The rest of the logic is for a selected project
        selected_project = projects[choice - 1]

        target_dir = artifacts_path / selected_project
        if not target_dir.is_dir():
            print(f"Artifacts folder for project '{selected_project}' not found at: {target_dir}")
            print(f"Creating directory: {target_dir}")
            target_dir.mkdir(parents=True)
        
        print(f"\nTarget directory: {target_dir}")
        
        print("\nScanning for label files and generating classes.txt files recursively...")
        generate_classes_txt_recursive(target_dir)

        # Change directory to the target directory
        os.chdir(target_dir)
        print(f"Changed current working directory to: {os.getcwd()}")
        
        print("\nLaunching labelImg...")
        try:
            subprocess.run([_resolve_labelimg()], check=True)
        except FileNotFoundError:
            print("Error: 'labelimg' command not found.")
            print("Please ensure the 'labelimg' uv environment is provisioned (uv sync --project engine/envs/labelimg).")
        except subprocess.CalledProcessError as e:
            print(f"An error occurred while running labelimg: {e}")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")

    finally:
        os.chdir(original_cwd)
        print(f"\nRestored original directory: {os.getcwd()}")
        if sys.stdout.isatty() or sys.stderr.isatty():
            input("Press Enter to continue...")


if __name__ == "__main__":
    main()
