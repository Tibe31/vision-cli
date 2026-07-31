import sys
import types
from pathlib import Path

import pytest

# --- Path setup --- #
AI_ENGINE_ROOT = Path(__file__).parent.parent
SCRIPTS_PATH = AI_ENGINE_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH))

import config_paths
from object_detection_rfdetr import export as rfdetr_export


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
