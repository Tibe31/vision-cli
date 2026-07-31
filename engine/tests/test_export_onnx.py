import sys
import types
from pathlib import Path

import pytest

# --- Path setup (mirror test_openvino_flow) --- #
AI_ENGINE_ROOT = Path(__file__).parent.parent
SCRIPTS_PATH = AI_ENGINE_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH / "onnx_export"))
sys.path.insert(0, str(SCRIPTS_PATH))

import config_paths
import export_onnx_model


def test_convert_rfdetr_names_and_cleans(monkeypatch, tmp_path):
    """RF-DETR export names the ONNX <run>_best.onnx and removes the scratch dir.

    ``rfdetr`` is heavy and lives in its own env, so a fake stand-in is injected:
    ``RFDETR.from_checkpoint`` returns an object whose ``export`` drops a dummy
    ``.onnx`` in the output dir — exactly the shape the converter relies on.
    """
    artifacts = tmp_path / "artifacts"
    monkeypatch.setitem(config_paths.PATHS, "artifacts", str(artifacts))

    # Fake rfdetr module.
    fake = types.ModuleType("rfdetr")

    class FakeRFDETR:
        @classmethod
        def from_checkpoint(cls, path, **kwargs):
            return cls()

        def export(self, output_dir, **kwargs):
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "inference_model.onnx").write_bytes(b"onnx-bytes")

    fake.RFDETR = FakeRFDETR
    monkeypatch.setitem(sys.modules, "rfdetr", fake)

    # A checkpoint under models/<run>/checkpoint_best_total.pth.
    run = "cmp_rfdetr_nano"
    ckpt = artifacts / "9" / "st1" / "models" / run / "checkpoint_best_total.pth"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"pth")

    export_onnx_model.convert_object_detection_rfdetr("9", "st1", str(ckpt))

    onnx_dir = artifacts / "9" / "st1" / "onnx_models"
    assert (onnx_dir / f"{run}_best.onnx").is_file()
    # The scratch export dir must be gone.
    assert not (onnx_dir / f"{run}_export").exists()


def test_convert_rfdetr_exits_when_no_onnx(monkeypatch, tmp_path):
    """If export produces no .onnx, the converter aborts (SystemExit)."""
    artifacts = tmp_path / "artifacts"
    monkeypatch.setitem(config_paths.PATHS, "artifacts", str(artifacts))

    fake = types.ModuleType("rfdetr")

    class FakeRFDETR:
        @classmethod
        def from_checkpoint(cls, path, **kwargs):
            return cls()

        def export(self, output_dir, **kwargs):
            Path(output_dir).mkdir(parents=True, exist_ok=True)  # writes nothing

    fake.RFDETR = FakeRFDETR
    monkeypatch.setitem(sys.modules, "rfdetr", fake)

    ckpt = artifacts / "9" / "st1" / "models" / "run" / "checkpoint_best_total.pth"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"pth")

    with pytest.raises(SystemExit):
        export_onnx_model.convert_object_detection_rfdetr("9", "st1", str(ckpt))
