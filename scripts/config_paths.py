'''
Single source of truth for all paths in the project.
Ensures that paths are consistent, dynamic, and easy to manage.
'''
import os
import sys

# Get the absolute path of the directory containing this file (scripts/)
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))

# Get the root of the ai-engine (one level up from scripts/)
AI_ENGINE_ROOT = os.path.dirname(SCRIPTS_DIR)

# Get the root of the entire project (one level up from ai-engine/)
AI_PROJECTS_ROOT = os.path.dirname(AI_ENGINE_ROOT)

# Define other key directories based on the roots
AI_DATA_ROOT = os.path.join(AI_PROJECTS_ROOT, "ai-data")

PATHS = {
    # Folder names
    "training_conf_key": "train_dir",
    "validation_conf_key": "val_dir",
    "testing_conf_key": "test_dir",
    "abnormal_conf_key": "abnormal_dir",

    # Root paths
    "ai_projects_root": AI_PROJECTS_ROOT,
    "ai_engine_root": AI_ENGINE_ROOT,
    "ai_data_root": AI_DATA_ROOT,

    # High-level directories
    "scripts": SCRIPTS_DIR,
    "artifacts": os.path.join(AI_DATA_ROOT, "artifacts"),
    "data": os.path.join(AI_DATA_ROOT, "data"),
    "templates": os.path.join(AI_DATA_ROOT, "templates"),

    # Script paths
    "parse_yaml": os.path.join(SCRIPTS_DIR, "parse_yaml.py"),
    "config_paths": os.path.join(SCRIPTS_DIR, "config_paths.py"),
    "update_model_config": os.path.join(SCRIPTS_DIR, "update_model_config.py"),

    # Model-specific script paths
    "anomaly_detection_train": os.path.join(SCRIPTS_DIR, "anomaly_detection", "train.py"),
    "anomaly_detection_test": os.path.join(SCRIPTS_DIR, "anomaly_detection", "test.py"),
    "classification_train": os.path.join(SCRIPTS_DIR, "classification", "train.py"),
    "classification_test": os.path.join(SCRIPTS_DIR, "classification", "test.py"),
    "object_detection_train": os.path.join(SCRIPTS_DIR, "object_detection", "train.py"),
    "object_detection_test": os.path.join(SCRIPTS_DIR, "object_detection", "test.py"),
    "segmentation_train": os.path.join(SCRIPTS_DIR, "segmentation", "train.py"),
    "segmentation_test": os.path.join(SCRIPTS_DIR, "segmentation", "test.py"),
    "segmentation_export": os.path.join(SCRIPTS_DIR, "segmentation", "onnx", "convert_to_onnx.py"),
    "yolov5_segmentation_train": os.path.join(SCRIPTS_DIR, "object_detection", "segment", "train.py"),
    "yolov5_segmentation_test": os.path.join(SCRIPTS_DIR, "object_detection", "segment", "predict.py")
}

if __name__ == "__main__":
    '''
    Allows fetching a specific path from the command line.
    Example: python config_paths.py classification_train
    '''
    if len(sys.argv) > 1:
        path_key = sys.argv[1]
        path_to_print = PATHS.get(path_key)
        if path_to_print:
            # Print the path with forward slashes for better compatibility
            print(path_to_print.replace("\\", "/"))
        else:
            sys.stderr.write(f"Error: Path key '{path_key}' not found in PATHS dictionary.\n")
            sys.exit(1)
    else:
        print("Usage: python config_paths.py <path_key>", file=sys.stderr)
        print("Available keys:", ", ".join(PATHS.keys()), file=sys.stderr)
        sys.exit(1)
