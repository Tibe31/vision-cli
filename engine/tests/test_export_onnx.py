import hashlib
import sys
import types
from pathlib import Path

import pytest

# --- Path setup --- #
AI_ENGINE_ROOT = Path(__file__).parent.parent
SCRIPTS_PATH = AI_ENGINE_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH))

import cli
import config_paths
from object_detection_rfdetr import export as rfdetr_export


def test_menu_exports_pretrained_without_project(tmp_path, monkeypatch):
    output = tmp_path / "chosen" / "atto.onnx"
    answers = iter(["3", "atto", "fp32", str(output)])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    fake = types.ModuleType("rfdetr")

    class Model:
        def __init__(self, *, device):
            assert device == "cpu"

        def export(self, *, output_dir, **kwargs):
            (Path(output_dir) / "inference_model.onnx").write_bytes(b"fixture")

    fake.RFDETRAtto = Model
    monkeypatch.setitem(sys.modules, "rfdetr", fake)

    def run_backend(env, script, args):
        assert env == "object_detection_rfdetr"
        monkeypatch.setattr(sys, "argv", [str(script), *args])
        return rfdetr_export.main()

    monkeypatch.setattr(cli.cli_utils, "run_in_env", run_backend)
    next(command for command in cli.COMMANDS if command.menu_key == "6").menu_run()
    assert output.read_bytes() == b"fixture"


def test_export_loads_metadata_free_official_atto_weights(tmp_path, monkeypatch):
    checkpoint = tmp_path / "rf-detr-atto.pth"
    checkpoint.write_bytes(b"official fixture")
    expected = hashlib.md5(checkpoint.read_bytes()).hexdigest()

    def missing_metadata(*args, **kwargs):
        raise ValueError("Checkpoint records no 'args' or 'model_config'")

    fake = types.ModuleType("rfdetr")
    fake.RFDETR = types.SimpleNamespace(from_checkpoint=missing_metadata)
    fake.RFDETRAtto = lambda **kwargs: kwargs
    registry = types.ModuleType("rfdetr_plus.assets.model_weights")
    registry.ModelWeights = types.SimpleNamespace(get_md5=lambda name: expected)
    monkeypatch.setitem(sys.modules, "rfdetr", fake)
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    assert rfdetr_export._load_for_export(str(checkpoint), True) == {
        "pretrain_weights": str(checkpoint), "device": "cpu",
    }

    checkpoint.write_bytes(b"custom weights")
    with pytest.raises(ValueError, match="records no"):
        rfdetr_export._load_for_export(str(checkpoint), False)


def _install_fake_rfdetr(monkeypatch, *, produce_onnx: bool):
    """Inject a fake ``rfdetr`` whose export optionally drops a dummy .onnx."""
    fake = types.ModuleType("rfdetr")

    class FakeRFDETR:
        @classmethod
        def from_checkpoint(cls, path, **kwargs):
            return cls()

        def export(self, output_dir, **kwargs):
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            if produce_onnx:
                (out / "inference_model.onnx").write_bytes(b"onnx-bytes")

    fake.RFDETR = FakeRFDETR
    monkeypatch.setitem(sys.modules, "rfdetr", fake)


def test_rfdetr_export_names_and_cleans(monkeypatch, tmp_path):
    """RF-DETR export names the ONNX <run>_best.onnx and removes the scratch dir.

    ``rfdetr`` is heavy and lives in its own env, so a fake stand-in is injected:
    ``RFDETR.from_checkpoint`` returns an object whose ``export`` drops a dummy
    ``.onnx`` — exactly the shape the exporter relies on.
    """
    artifacts = tmp_path / "artifacts"
    monkeypatch.setitem(config_paths.PATHS, "artifacts", str(artifacts))
    _install_fake_rfdetr(monkeypatch, produce_onnx=True)

    run = "cmp_rfdetr_nano"
    ckpt = artifacts / "9" / "st1" / "models" / run / "checkpoint_best_total.pth"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"pth")

    rfdetr_export.export_to_onnx("9", "st1", str(ckpt))

    onnx_dir = artifacts / "9" / "st1" / "onnx_models"
    assert (onnx_dir / f"{run}_best.onnx").is_file()
    assert not (onnx_dir / f"{run}_export").exists()  # scratch dir removed


def test_rfdetr_export_raises_when_no_onnx(monkeypatch, tmp_path):
    """If export produces no .onnx, export_to_onnx raises (the CLI turns it into rc=1)."""
    artifacts = tmp_path / "artifacts"
    monkeypatch.setitem(config_paths.PATHS, "artifacts", str(artifacts))
    _install_fake_rfdetr(monkeypatch, produce_onnx=False)

    ckpt = artifacts / "9" / "st1" / "models" / "run" / "checkpoint_best_total.pth"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"pth")

    with pytest.raises(FileNotFoundError):
        rfdetr_export.export_to_onnx("9", "st1", str(ckpt))

def test_rfdetr_compact_export_keeps_standard_onnx(monkeypatch, tmp_path):
    monkeypatch.setitem(config_paths.PATHS, "artifacts", str(tmp_path))
    fake = types.ModuleType("rfdetr")

    class FakeAtto:
        @classmethod
        def from_checkpoint(cls, path, *, device):
            assert device == "cpu"
            return cls()

        def export_cpu_onnx(self, output_dir, *, output_name, size_limit_bytes):
            assert size_limit_bytes == 8_000_000
            path = output_dir / output_name
            path.write_bytes(b"compact")
            return path

    fake.RFDETR = FakeAtto
    monkeypatch.setitem(sys.modules, "rfdetr", fake)
    standard = tmp_path / "9/st1/onnx_models/run_best.onnx"
    standard.parent.mkdir(parents=True)
    standard.write_bytes(b"standard")
    checkpoint = tmp_path / "9/st1/models/run/checkpoint_best_total.pth"

    path = rfdetr_export.export_to_onnx(
        "9", "st1", str(checkpoint), compact_cpu=True, size_limit_bytes=8_000_000,
    )

    assert path == standard.with_name("run_rfdetr_cpu.onnx")
    assert path.read_bytes() == b"compact"
    assert standard.read_bytes() == b"standard"
