"""Helpers for the Vision CLI: uv environment resolution and task launching.

Replaces the logic previously spread across the ``scripts/bat/*.bat`` files.
Each ML task runs in its own isolated uv environment under ``engine/envs/<env>``
(incompatible dependency trees), so the orchestration layer must provision the
right environment on demand and launch the task script with that environment's
interpreter — exactly what ``_resolve_py.bat`` used to do.
"""

import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

from config_paths import PATHS

ENGINE_ROOT = Path(PATHS["ai_engine_root"])
SCRIPTS_DIR = Path(PATHS["scripts"])


def check_uv() -> bool:
    """Return True if the ``uv`` executable is available on PATH."""
    return shutil.which("uv") is not None


def _project_dir(env_name: str) -> Path:
    """Return the uv project directory for an environment name.

    ``"engine"`` maps to the orchestration project (engine root); any other
    name maps to ``engine/envs/<env_name>``.
    """
    if env_name == "engine":
        return ENGINE_ROOT
    return ENGINE_ROOT / "envs" / env_name


def resolve_python(env_name: str) -> Optional[Path]:
    """Resolve the interpreter for a uv environment, provisioning it if missing.

    Mirrors ``_resolve_py.bat``: if the environment's ``.venv`` does not exist
    yet, it is created on demand with ``uv sync`` (uv downloads the pinned
    Python and dependencies). Returns the path to the interpreter, or ``None``
    if the project is unknown or ``uv sync`` fails.
    """
    proj_dir = _project_dir(env_name)
    if not (proj_dir / "pyproject.toml").exists():
        print(f"[ERRORE] Ambiente uv non trovato: {proj_dir}", file=sys.stderr)
        return None

    venv_py = proj_dir / ".venv" / "Scripts" / "python.exe"
    if not venv_py.exists():
        print(f"[uv] Ambiente '{env_name}' non ancora creato. Eseguo 'uv sync'...")
        result = subprocess.run(["uv", "sync", "--project", str(proj_dir)])
        if result.returncode != 0:
            print(f"[ERRORE] 'uv sync' fallito per '{env_name}'.", file=sys.stderr)
            return None

    return venv_py


def _task_env() -> dict:
    """Return an environment dict with ``scripts/`` prepended to PYTHONPATH."""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SCRIPTS_DIR}{os.pathsep}{existing}" if existing else str(SCRIPTS_DIR)
    return env


def run_in_env(env_name: str, script: Path, args: Sequence[str], cwd: Optional[Path] = None) -> int:
    """Run ``script`` with ``args`` using the interpreter of ``env_name``.

    Ensures ``scripts/`` is importable (PYTHONPATH) so the task can import the
    shared modules (``config_paths`` etc.). Returns the subprocess return code
    (or 1 if the environment could not be resolved).
    """
    python = resolve_python(env_name)
    if python is None:
        return 1
    cmd = [str(python), str(script), *[str(a) for a in args]]
    return subprocess.run(cmd, env=_task_env(), cwd=str(cwd) if cwd else None).returncode


def run_capture(env_name: str, script: Path, args: Sequence[str]) -> Optional[str]:
    """Run a script and capture its stdout (stripped), or ``None`` on failure.

    Used for the export scripts' ``--stage select_*`` handshakes that print a
    machine-readable result on stdout.
    """
    python = resolve_python(env_name)
    if python is None:
        return None
    cmd = [str(python), str(script), *[str(a) for a in args]]
    proc = subprocess.run(cmd, env=_task_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        return None
    return proc.stdout.strip()


def resolve_env_for_model_type(model_type: str, model_env: Optional[str] = None) -> str:
    """Map a model type (and optional explicit env) to its uv environment name.

    ``yolov5_segmentation`` shares the ``object_detection`` environment.
    """
    env = model_env or model_type
    if env == "yolov5_segmentation":
        env = "object_detection"
    return env
