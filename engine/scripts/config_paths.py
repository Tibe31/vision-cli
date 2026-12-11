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

    python config_paths.py data
    # → C:/Users/.../vision-cli/data/datasets
"""

import os
import sys
from pathlib import Path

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

def _datasets_path(root: Path) -> Path:
    datasets = root / "datasets"
    if datasets.is_dir():
        return datasets
    legacy = root / "data"
    if legacy.is_dir() and any(
        item.suffix == ".dvc" or (item / "ml_pipeline.yaml").is_file()
        for item in legacy.iterdir()
    ):
        return legacy
    return datasets


# ---------------------------------------------------------------------------
# Semantic config-file keys
# These are YAML key names used inside a project's config.yaml — NOT paths.
# ---------------------------------------------------------------------------

CONFIG_KEYS: dict[str, str] = {
    "training_conf_key": "train_dir",
    "validation_conf_key": "val_dir",
    "testing_conf_key": "test_dir",
    "abnormal_conf_key": "abnormal_dir",
}

# ---------------------------------------------------------------------------
# Resolved filesystem paths
# ---------------------------------------------------------------------------

PATHS: dict[str, str] = {
    # --- Semantic config keys (kept here for backward compatibility) ---
    **CONFIG_KEYS,

    # --- Root directories ---
    "ai_projects_root": AI_PROJECTS_ROOT,
    "ai_engine_root": ENGINE_ROOT,
    "ai_data_root": AI_DATA_ROOT,

    # --- High-level data directories ---
    "scripts": SCRIPTS_DIR,
    "artifacts": os.path.join(AI_DATA_ROOT, "artifacts"),
    "data": str(_datasets_path(Path(AI_DATA_ROOT))),
    "templates": os.path.join(AI_DATA_ROOT, "templates"),
    # Shared cache for auto-downloaded pretrained base weights (e.g. Ultralytics
    # yolov5n.pt). Kept out of the repo root and reused across all projects.
    "pretrained": os.path.join(AI_DATA_ROOT, "pretrained"),

    # --- Shared orchestration scripts ---
    "config_paths": os.path.join(SCRIPTS_DIR, "config_paths.py"),
    "update_model_config": os.path.join(SCRIPTS_DIR, "update_model_config.py"),

    # Per-task train/test scripts + the uv env each runs in are declared in the
    # backend registry (scripts/backends.py), which the CLI consults directly.

    # --- Task export helpers still referenced by path ---
    "segmentation_export": os.path.join(
        SCRIPTS_DIR, "segmentation", "onnx", "convert_to_onnx.py"
    ),
}


def project_config_path(commessa: str, modello: str) -> Path:
    run = os.getenv("VISION_RUN_DIR")
    if run:
        return Path(run) / "config.yaml"
    return Path(PATHS["data"]) / commessa / modello / "config.yaml"


def project_artifacts_path(commessa: str, modello: str) -> Path:
    run = os.getenv("VISION_RUN_DIR")
    if run:
        return Path(run)
    return Path(PATHS["artifacts"]) / commessa / modello


def dataset_view_dir(project: Path, run: Path) -> Path:
    project = Path(project)
    return project.parents[2] / "dataset_views" / project.parent.name / project.name / Path(run).name


def run_split_dir(project: Path, run: Path) -> Path:
    split = dataset_view_dir(project, run) / "tmp_split"
    legacy = Path(run) / "tmp_split"
    return legacy if not split.exists() and legacy.is_dir() else split


def training_models_path(artifacts_root: Path, run_name: str) -> Path:
    """Resolve the checkpoint directory for isolated and standalone training."""
    models_dir = artifacts_root / "models"
    return models_dir if os.getenv("VISION_RUN_DIR") else models_dir / run_name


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
