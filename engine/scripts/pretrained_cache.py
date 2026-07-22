"""Keep Ultralytics' auto-downloaded base weights in a shared cache.

Ultralytics downloads a bare weight name (e.g. ``yolov5n.pt``) into the *current
working directory* — which for the CLI is the repo root, so the file clutters
the checkout and is re-downloaded once per project. These pretrained bases are
shared across every project, so loading the model with the working directory set
to a single cache dir (``PATHS["pretrained"]``) makes the download land there
once and be reused afterwards.

Why a working-directory switch rather than passing an absolute path: Ultralytics
applies its own legacy remap (``yolov5n`` -> ``yolov5nu``) **only** for bare
weight names — handing it an absolute ``.../yolov5n.pt`` path defeats the remap
(that asset doesn't exist) and the download fails. Keeping the bare name and
redirecting the download location preserves the remap and works for every YOLO
generation.
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

scripts_dir = os.path.abspath(os.path.dirname(__file__))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

from config_paths import PATHS


@contextlib.contextmanager
def cache_cwd():
    """Run a block with the CWD set to the shared pretrained-weights cache.

    Load the Ultralytics model inside this context (``with cache_cwd(): YOLO(...)``)
    so any auto-download lands in — and is reused from — the shared cache instead
    of the repo root. The bare model name is kept, so the legacy ``yolov5n`` ->
    ``yolov5nu`` remap still applies. The working directory is always restored.
    """
    cache = Path(PATHS["pretrained"])
    cache.mkdir(parents=True, exist_ok=True)
    prev = os.getcwd()
    os.chdir(cache)
    try:
        yield cache
    finally:
        os.chdir(prev)
