"""Unit tests for the Python CLI orchestration helpers.

These cover the pure logic that used to live (untested) inside the
``scripts/bat/*.bat`` launchers — environment-name mapping and uv project
resolution — now exercisable in plain Python.
"""

import sys
from pathlib import Path

import pytest

SCRIPTS_PATH = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH))

import backends  # noqa: E402
import cli  # noqa: E402
import cli_utils  # noqa: E402


@pytest.mark.parametrize(
    "model_type, model_env, expected",
    [
        ("object_detection", None, "object_detection"),
        ("classification", None, "classification"),
        # yolov5 segmentation shares the object_detection environment
        ("yolov5_segmentation", None, "object_detection"),
        # an explicit env override wins over the model type
        ("segmentation", "custom_env", "custom_env"),
        # ... unless it is the yolov5_segmentation alias, which is remapped
        ("anything", "yolov5_segmentation", "object_detection"),
    ],
)
def test_env_for(model_type, model_env, expected):
    assert backends.env_for(model_type, model_env) == expected


def test_registry_backends_are_consistent():
    for name, be in backends.REGISTRY.items():
        assert be.name == name
        # every declared train/test script must actually exist on disk
        assert be.train_path.exists(), f"{name}: missing {be.train_path}"
        assert be.test_path.exists(), f"{name}: missing {be.test_path}"
        assert be.test_conf_flag in ("--conf-thres", "--threshold")


def test_backend_lookup():
    assert backends.get_backend("segmentation").supports_input_size is True
    assert backends.get_backend("object_detection").test_conf_flag == "--conf-thres"
    assert backends.get_backend("anomaly_detection").needs_test_folder is False
    assert backends.get_backend("nope") is None


def test_config_file_folder():
    assert cli._config_file_folder("111/st1_bobina/config.yaml") == "st1_bobina"
    assert cli._config_file_folder(None) is None
    assert cli._config_file_folder("single") is None


def test_check_model_config_ok(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DATA", tmp_path)
    # a model whose folder + config.yaml exist -> OK
    (tmp_path / "OK" / "m1").mkdir(parents=True)
    (tmp_path / "OK" / "m1" / "config.yaml").write_text("x: 1")
    assert cli._check_model_config("OK", {"model": "m1"}) is True


def test_check_model_config_folder_mismatch(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "DATA", tmp_path)
    # folder renamed to st1_bobina but the 'model' field still says st1:
    # config.yaml is missing under st1 and the mismatch must be called out.
    (tmp_path / "BAD" / "st1_bobina").mkdir(parents=True)
    (tmp_path / "BAD" / "st1_bobina" / "config.yaml").write_text("x: 1")
    ok = cli._check_model_config(
        "BAD", {"model": "st1", "config_file": "BAD/st1_bobina/config.yaml"}
    )
    assert ok is False
    out = capsys.readouterr().out
    assert "st1_bobina" in out and "config.yaml non trovato" in out


def test_project_dir_engine_vs_task():
    engine = cli_utils._project_dir("engine")
    task = cli_utils._project_dir("classification")
    assert engine == cli_utils.ENGINE_ROOT
    assert task == cli_utils.ENGINE_ROOT / "envs" / "classification"


def test_task_env_prepends_scripts_to_pythonpath(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")
    env = cli_utils._task_env()
    first = env["PYTHONPATH"].split(";")[0]
    assert first == str(cli_utils.SCRIPTS_DIR)
    assert "/somewhere/else" in env["PYTHONPATH"]
