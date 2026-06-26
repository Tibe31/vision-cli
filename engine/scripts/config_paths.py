"""Central path registry for the vision-cli platform.

Provides two public constants:

* ``CONFIG_KEYS`` — semantic keys used to look up directory names inside a
  project's ``config.yaml`` (e.g. the YAML key that stores the training
  folder path).  These are *not* filesystem paths.

* ``PATHS`` — a flat dict of all resolved filesystem paths.  It also
  contains the ``CONFIG_KEYS`` entries for backward compatibility so that
  callers that imported them from here continue to work without changes.

The data root is resolved in the following order:

1. ``VISION_DATA_ROOT`` environment variable (absolute path).
2. ``VISION_DATA_ROOT`` defined in ``.env`` file in the engine root.
3. Sibling ``data`` directory next to the ``engine`` checkout.

Command-line usage::

    python config_paths.py <path_key>

Example::

    python config_paths.py classification_train
    # → C:/Users/.../vision-cli/engine/scripts/classification/train.py
"""

import os
import sys
from typing import Dict

# ---------------------------------------------------------------------------
# .env support — load before reading environment variables
# ---------------------------------------------------------------------------

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv not installed — graceful fallback
    load_dotenv = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Directory constants
# ---------------------------------------------------------------------------

SCRIPTS_DIR: str = os.path.dirname(os.path.abspath(__file__))
ENGINE_ROOT: str = os.path.dirname(SCRIPTS_DIR)
AI_PROJECTS_ROOT: str = os.path.dirname(ENGINE_ROOT)

if load_dotenv is not None:
    load_dotenv(os.path.join(ENGINE_ROOT, ".env"))

AI_DATA_ROOT: str = os.getenv("VISION_DATA_ROOT") or os.path.join(
    AI_PROJECTS_ROOT, "data"
)

# ---------------------------------------------------------------------------
# Semantic config-file keys
# These are YAML key names used inside a project's config.yaml — NOT paths.
# ---------------------------------------------------------------------------

CONFIG_KEYS: Dict[str, str] = {
    "training_conf_key": "train_dir",
    "validation_conf_key": "val_dir",
    "testing_conf_key": "test_dir",
    "abnormal_conf_key": "abnormal_dir",
}

# ---------------------------------------------------------------------------
# Resolved filesystem paths
# ---------------------------------------------------------------------------

PATHS: Dict[str, str] = {
    # --- Semantic config keys (kept here for backward compatibility) ---
    **CONFIG_KEYS,

    # --- Root directories ---
    "ai_projects_root": AI_PROJECTS_ROOT,
    "ai_engine_root": ENGINE_ROOT,
    "ai_data_root": AI_DATA_ROOT,

    # --- High-level data directories ---
    "scripts": SCRIPTS_DIR,
    "artifacts": os.path.join(AI_DATA_ROOT, "artifacts"),
    "data": os.path.join(AI_DATA_ROOT, "data"),
    "templates": os.path.join(AI_DATA_ROOT, "templates"),

    # --- Shared orchestration scripts ---
    "model_selector": os.path.join(SCRIPTS_DIR, "model_selector.py"),
    "parse_yaml": os.path.join(SCRIPTS_DIR, "model_selector.py"),  # backward-compat alias
    "config_paths": os.path.join(SCRIPTS_DIR, "config_paths.py"),
    "update_model_config": os.path.join(SCRIPTS_DIR, "update_model_config.py"),

    # --- Task-specific training scripts ---
    "anomaly_detection_train": os.path.join(SCRIPTS_DIR, "anomaly_detection", "train.py"),
    "anomaly_detection_test": os.path.join(SCRIPTS_DIR, "anomaly_detection", "test.py"),
    "classification_train": os.path.join(SCRIPTS_DIR, "classification", "train.py"),
    "classification_test": os.path.join(SCRIPTS_DIR, "classification", "test.py"),
    "object_detection_train": os.path.join(SCRIPTS_DIR, "object_detection", "train.py"),
    "object_detection_test": os.path.join(SCRIPTS_DIR, "object_detection", "test.py"),
    "segmentation_train": os.path.join(SCRIPTS_DIR, "segmentation", "train.py"),
    "segmentation_test": os.path.join(SCRIPTS_DIR, "segmentation", "test.py"),
    "segmentation_export": os.path.join(
        SCRIPTS_DIR, "segmentation", "onnx", "convert_to_onnx.py"
    ),
    # YOLO segmentation shares the unified Ultralytics wrappers; the segmentation
    # task is selected per project via a `-seg` model in config.yaml
    # (e.g. `model: yolo11s-seg`).
    "yolov5_segmentation_train": os.path.join(SCRIPTS_DIR, "object_detection", "train.py"),
    "yolov5_segmentation_test": os.path.join(SCRIPTS_DIR, "object_detection", "test.py"),
}


if __name__ == "__main__":
    if len(sys.argv) > 1:
        key = sys.argv[1]
        value = PATHS.get(key)
        if value:
            print(value.replace("\\", "/"))
        else:
            sys.stderr.write(f"Error: key '{key}' not found.\nAvailable: {', '.join(PATHS)}\n")
            sys.exit(1)
    else:
        sys.stderr.write("Usage: python config_paths.py <path_key>\n")
        sys.stderr.write(f"Available keys: {', '.join(PATHS)}\n")
        sys.exit(1)
