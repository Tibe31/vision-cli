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
        print(f"[ERROR] uv environment not found: {proj_dir}", file=sys.stderr)
        return None

    venv_py = proj_dir / ".venv" / "Scripts" / "python.exe"
    if not venv_py.exists():
        print(f"[uv] Environment '{env_name}' not created yet. Running 'uv sync'...")
        result = subprocess.run(["uv", "sync", "--project", str(proj_dir)])
        if result.returncode != 0:
            print(f"[ERROR] 'uv sync' failed for '{env_name}'.", file=sys.stderr)
            return None

    return venv_py


def _task_env(venv_python: Optional[Path] = None, run_dir: Optional[Path] = None) -> dict:
    """Build the environment for a task subprocess.

    Two adjustments over the inherited environment:

    * ``scripts/`` is prepended to ``PYTHONPATH`` so tasks can import the shared
      modules (``config_paths`` etc.).
    * when a task interpreter is given, the directory that contains it — the
      venv's ``Scripts`` (Windows) / ``bin`` (POSIX) — is prepended to ``PATH``.

    The second point matters because the CLI launches each task's interpreter
    **directly** rather than *activating* its venv (as the old ``.bat`` flow did).
    Without it, a task that shells out to a console script bundled in its own venv
    (``dvc``, ``mo``/``ovc``, …) would not find it on ``PATH``. Prepending the
    venv's script dir makes those tools resolve to the ones the task was built
    with — the same result activation would give.
    """
    env = os.environ.copy()
    if run_dir is not None:
        env["VISION_RUN_DIR"] = str(run_dir.resolve())
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SCRIPTS_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(SCRIPTS_DIR)
    if venv_python is not None:
        scripts_dir = str(Path(venv_python).parent)
        existing_path = env.get("PATH", "")
        env["PATH"] = f"{scripts_dir}{os.pathsep}{existing_path}" if existing_path else scripts_dir
    return env


def run_in_env(env_name: str, script: Path, args: Sequence[str], cwd: Optional[Path] = None,
               *, run_dir: Optional[Path] = None) -> int:
    """Run ``script`` with ``args`` using the interpreter of ``env_name``.

    Ensures ``scripts/`` is importable (PYTHONPATH) and the env's console scripts
    are on PATH (see :func:`_task_env`). Returns the subprocess return code (or 1
    if the environment could not be resolved).
    """
    python = resolve_python(env_name)
    if python is None:
        return 1
    cmd = [str(python), str(script), *[str(a) for a in args]]
    return subprocess.run(cmd, env=_task_env(python, run_dir), cwd=str(cwd) if cwd else None).returncode


def run_streamlit(env_name: str, app_path: Path, args: Sequence[str], port: int = 8501,
                  *, run_dir: Optional[Path] = None) -> int:
    """Launch a Streamlit app (``streamlit run``) with the interpreter of ``env_name``.

    Runs ``python -m streamlit run <app> --server.port <port> -- <args>`` so the
    app loads in the task's env (where the model's deps live). Blocking until the
    user stops it (Ctrl+C). Returns the subprocess return code (or 1 if the
    environment could not be resolved).
    """
    python = resolve_python(env_name)
    if python is None:
        return 1
    cmd = [
        str(python), "-m", "streamlit", "run", str(app_path),
        "--server.port", str(port), "--server.address", "127.0.0.1",
        "--browser.gatherUsageStats", "false",
        "--", *[str(a) for a in args],
    ]
    return subprocess.run(cmd, env=_task_env(python, run_dir)).returncode


def run_capture(env_name: str, script: Path, args: Sequence[str]) -> Optional[str]:
    """Run a script and capture its stdout (stripped), or ``None`` on failure.

    Used for the export scripts' ``--stage select_*`` handshakes that print a
    machine-readable result on stdout. Only stdout is captured: these scripts
    render their interactive selection menus on **stderr** (and read the choice
    from stdin), so stderr must stay attached to the console — capturing it
    would leave the user staring at a blank prompt (the pre-Python BAT flow
    used ``FOR /F``, which also captured stdout only).
    """
    python = resolve_python(env_name)
    if python is None:
        return None
    cmd = [str(python), str(script), *[str(a) for a in args]]
    proc = subprocess.run(cmd, env=_task_env(python), stdout=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()
