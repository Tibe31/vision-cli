import os
import glob

def select_model_interactively(model_dir: str, file_extension: str = None) -> str:
    """
    Scans a directory for model files and interactively asks the user to select one if multiple are found.

    Args:
        model_dir (str): The path to the directory containing the model files.
        file_extension (str, optional): The file extension of the models to look for (e.g., '.pt', '.ckpt'). 
                                        If None, all files/dirs not starting with '.' will be listed. Defaults to None.

    Raises:
        FileNotFoundError: If the model_dir does not exist or if no models are found in the directory.

    Returns:
        str: The full path to the selected model file.
    """
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model directory not found at: {model_dir}")

    if file_extension:
        # Search using glob for a specific extension
        search_pattern = os.path.join(model_dir, f"*{file_extension}")
        model_files = sorted(glob.glob(search_pattern))
    else:
        # List all files/dirs, excluding hidden ones
        model_files = sorted([os.path.join(model_dir, f) for f in os.listdir(model_dir) if not f.startswith('.')])

    if not model_files:
        error_msg = f"No '{file_extension}' model file found in directory: {model_dir}" if file_extension else f"No models found in {model_dir}"
        raise FileNotFoundError(error_msg)
    
    selected_model_path = ""
    if len(model_files) == 1:
        selected_model_path = model_files[0]
        print(f"Found single model, using: {os.path.basename(selected_model_path)}")
    else:
        separator = "=" * 47
        print(separator)
        print("Modelli disponibili. Scegli quale usare:")
        print(separator)
        for i, f_path in enumerate(model_files):
            print(f"  [{i+1}] {os.path.basename(f_path)}")
        print(separator)
        
        while True:
            try:
                choice = int(input(f"Inserisci il numero del modello (1-{len(model_files)}): "))
                if 1 <= choice <= len(model_files):
                    selected_model_path = model_files[choice - 1]
                    break
                else:
                    print(f"Numero non valido. Inserisci un numero tra 1 e {len(model_files)}.")
            except ValueError:
                print("Input non valido. Inserisci un numero.")
    
    print(f"Loading model from: {selected_model_path}")
    return selected_model_path
