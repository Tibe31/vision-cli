"""Exercise project scaffolding and dataset validation in real CLI processes."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[1]
CLI = ENGINE / "scripts" / "cli.py"
GENERATOR = ENGINE / "tests" / "e2e" / "make_project.py"


@pytest.mark.parametrize("task", [
    "classification",
    "object_detection",
    "yolo_segmentation",
    "object_detection_rfdetr",
    "rfdetr_segmentation",
    "segmentation",
    "anomaly_detection",
])
def test_generated_dataset_passes_cli_health_check(tmp_path, task):
    result = _check_generated_project(tmp_path, task)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Health check dataset - smoke/model" in result.stdout


def test_corrupt_image_fails_cli_health_check(tmp_path):
    result = _check_generated_project(tmp_path, "object_detection", corrupt=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Blocking errors present" in result.stdout
    assert "img_00.png" in result.stdout


def _check_generated_project(root, task, *, corrupt=False):
    shutil.copytree(ENGINE.parent / "data" / "templates", root / "templates")
    env = dict(os.environ, VISION_DATA_ROOT=str(root), PYTHONIOENCODING="utf-8")
    generated = subprocess.run(
        [sys.executable, str(GENERATOR), task, "smoke", "model"],
        env=env, capture_output=True, encoding="utf-8", timeout=30,
    )
    assert generated.returncode == 0, generated.stdout + generated.stderr
    if corrupt:
        image = root / "datasets" / "smoke" / "model" / "dataset" / "images" / "img_00.png"
        image.write_bytes(b"not an image")
    return subprocess.run(
        [sys.executable, str(CLI), "check-dataset", "smoke", "model"],
        env=env, capture_output=True, encoding="utf-8", timeout=30,
    )
