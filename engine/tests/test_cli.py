"""Unit tests for the Python CLI orchestration helpers.

These cover the pure logic that used to live (untested) inside the
``scripts/bat/*.bat`` launchers — environment-name mapping and uv project
resolution — now exercisable in plain Python.
"""

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_PATH = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH))

import backends  # noqa: E402
import cli  # noqa: E402
import cli_utils  # noqa: E402
import config_paths  # noqa: E402
import model_selector  # noqa: E402


@pytest.mark.parametrize(
    "model_type, model_env, expected",
    [
        ("object_detection", None, "object_detection"),
        ("classification", None, "classification"),
        # YOLO segmentation shares the object_detection environment
        ("yolo_segmentation", None, "object_detection"),
        # an explicit env override wins over the model type
        ("segmentation", "custom_env", "custom_env"),
        # ... unless it is the yolo_segmentation alias, which is remapped
        ("anything", "yolo_segmentation", "object_detection"),
    ],
)
def test_env_for(model_type, model_env, expected):
    assert backends.env_for(model_type, model_env) == expected


def test_registry_backends_are_consistent():
    for name, be in backends.REGISTRY.items():
        assert be.name == name
        # every declared train/test/evaluate script must actually exist on disk
        assert be.train_path.exists(), f"{name}: missing {be.train_path}"
        assert be.test_path.exists(), f"{name}: missing {be.test_path}"
        if be.evaluate is not None:
            assert be.evaluate_path.exists(), f"{name}: missing {be.evaluate_path}"
        assert be.test_conf_flag in ("--conf-thres", "--threshold")


def test_registry_evaluate_coverage():
    # every task except anomaly (metrics come from anomalib's own test stage)
    # must declare a quantitative-evaluation script
    for name, be in backends.REGISTRY.items():
        if name == "anomaly_detection":
            assert be.evaluate is None
        else:
            assert be.evaluate is not None, f"{name}: evaluate script missing"


def test_backend_lookup():
    assert backends.get_backend("segmentation").supports_input_size is True
    assert backends.get_backend("object_detection").test_conf_flag == "--conf-thres"
    assert backends.get_backend("anomaly_detection").needs_test_folder is False
    assert backends.get_backend("nope") is None


def test_rfdetr_backend():
    # RF-DETR is a distinct object-detection backend with its own uv env.
    assert backends.env_for("object_detection_rfdetr", None) == "object_detection_rfdetr"
    be = backends.get_backend("object_detection_rfdetr")
    assert be is not None
    assert be.env == "object_detection_rfdetr"
    assert be.test_conf_flag == "--conf-thres"
    assert be.needs_test_folder is True


def test_rfdetr_segmentation_backend():
    # RF-DETR instance segmentation shares the rfdetr env/scripts, is a distinct
    # model type, and carries the same (ImageNet) calibration + an evaluate flow.
    be = backends.get_backend("rfdetr_segmentation")
    assert be is not None
    assert be.env == "object_detection_rfdetr"
    assert backends.env_for("rfdetr_segmentation", None) == "object_detection_rfdetr"
    assert be.calib_normalization == "imagenet"
    assert be.evaluate is not None
    # shares the same scripts as the detection backend
    assert be.train == backends.get_backend("object_detection_rfdetr").train


def test_calib_normalization_profiles():
    # [0,1]-only models (classification, Ultralytics YOLO) vs ImageNet-normalised
    # models (segmentation, RF-DETR) — drives the OpenVINO INT8 calibration.
    assert backends.get_backend("classification").calib_normalization == "zero_one"
    assert backends.get_backend("object_detection").calib_normalization == "zero_one"
    assert backends.get_backend("yolo_segmentation").calib_normalization == "zero_one"
    assert backends.get_backend("segmentation").calib_normalization == "imagenet"
    assert backends.get_backend("object_detection_rfdetr").calib_normalization == "imagenet"
    assert backends.get_backend("rfdetr_segmentation").calib_normalization == "imagenet"


def test_rfdetr_is_segmentation_helper():
    pytest.importorskip("supervision")
    from object_detection_rfdetr.yolo_coco import (
        is_segmentation,
        resolve_variant_class_name,
    )
    assert is_segmentation("rfdetr_seg_nano") is True
    assert is_segmentation("rfdetr_nano") is False
    assert resolve_variant_class_name("rfdetr_seg_small") == "RFDETRSegSmall"
    assert resolve_variant_class_name("rfdetr_medium") == "RFDETRMedium"
    assert resolve_variant_class_name("boh") == "RFDETRSmall"  # default


def test_remove_model_entry(tmp_path, monkeypatch):
    import config_paths
    import create_project
    monkeypatch.setitem(config_paths.PATHS, "data", str(tmp_path))
    (tmp_path / "C1").mkdir()
    (tmp_path / "C1" / "ml_pipeline.yaml").write_text(
        "project_name: C1\nmodels:\n"
        "  - model: st1\n    type: classification\n"
        "  - model: st2\n    type: object_detection\n"
    )
    removed, remaining = create_project.remove_model_entry("C1", "st1")
    assert removed == 1 and remaining == 1
    text = (tmp_path / "C1" / "ml_pipeline.yaml").read_text()
    assert "st1" not in text and "st2" in text
    # removing a non-existent model changes nothing
    assert create_project.remove_model_entry("C1", "nope") == (0, 1)
    # missing pipeline file -> (0, 0)
    assert create_project.remove_model_entry("CX", "st1") == (0, 0)


def test_cmd_remove_model_deletes_entry_and_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DATA", tmp_path / "data")
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path / "artifacts")
    import config_paths
    monkeypatch.setitem(config_paths.PATHS, "data", str(tmp_path / "data"))
    # project with two models, folders present
    (tmp_path / "data" / "C1" / "st1" / "dataset").mkdir(parents=True)
    (tmp_path / "data" / "C1" / "st1" / "config.yaml").write_text("x: 1")
    (tmp_path / "artifacts" / "C1" / "st1" / "models").mkdir(parents=True)
    (tmp_path / "data" / "C1" / "ml_pipeline.yaml").write_text(
        "models:\n  - model: st1\n    type: classification\n"
        "  - model: st2\n    type: classification\n"
    )
    monkeypatch.setattr(
        cli.model_selector, "choose_model",
        lambda commessa, modello=None: {"model": "st1", "type": "classification"},
    )
    monkeypatch.setattr("builtins.input", lambda *_: "y")  # confirm

    cli.cmd_remove_model("C1", "st1")

    assert not (tmp_path / "data" / "C1" / "st1").exists()       # data folder gone
    assert not (tmp_path / "artifacts" / "C1" / "st1").exists()  # artifacts gone
    ml = (tmp_path / "data" / "C1" / "ml_pipeline.yaml").read_text()
    assert "st1" not in ml and "st2" in ml                        # entry removed, other kept


def test_cmd_remove_model_keep_data(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DATA", tmp_path / "data")
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path / "artifacts")
    import config_paths
    monkeypatch.setitem(config_paths.PATHS, "data", str(tmp_path / "data"))
    (tmp_path / "data" / "C1" / "st1").mkdir(parents=True)
    (tmp_path / "data" / "C1" / "ml_pipeline.yaml").write_text(
        "models:\n  - model: st1\n    type: classification\n"
    )
    monkeypatch.setattr(
        cli.model_selector, "choose_model",
        lambda commessa, modello=None: {"model": "st1", "type": "classification"},
    )
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("no prompt with --yes"))

    cli.cmd_remove_model("C1", "st1", keep_data=True, assume_yes=True)

    assert (tmp_path / "data" / "C1" / "st1").exists()   # data kept
    assert "st1" not in (tmp_path / "data" / "C1" / "ml_pipeline.yaml").read_text()


def test_model_type_for(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DATA", tmp_path)
    (tmp_path / "C1").mkdir()
    (tmp_path / "C1" / "ml_pipeline.yaml").write_text(
        "models:\n  - model: st1\n    type: object_detection_rfdetr\n"
    )
    assert cli._model_type_for("C1", "st1") == "object_detection_rfdetr"
    assert cli._model_type_for("C1", "nope") is None  # model not listed
    assert cli._model_type_for("CX", "st1") is None    # commessa without ml_pipeline


def test_yolo_to_coco_conversion(tmp_path):
    """The YOLO->COCO converter must produce a roboflow-layout COCO dataset.

    Skipped unless ``supervision`` is importable (it lives in the
    object_detection_rfdetr env, not the tests env); the end-to-end smoke test
    exercises it in the real env.
    """
    import json

    pytest.importorskip("PIL")
    pytest.importorskip("supervision")
    from object_detection_rfdetr.yolo_coco import build_coco_dataset
    from PIL import Image

    # One train image (100x50) with a single centered box (class 0), one val image.
    for split in ("train", "val"):
        img_dir = tmp_path / split / "images"
        lbl_dir = tmp_path / split / "labels"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        Image.new("RGB", (100, 50), "white").save(img_dir / "a.png")
        (lbl_dir / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n")

    dest = build_coco_dataset(
        {
            "train": (str(tmp_path / "train" / "images"), str(tmp_path / "train" / "labels")),
            "valid": (str(tmp_path / "val" / "images"), str(tmp_path / "val" / "labels")),
        },
        {0: "oggetto"},
        tmp_path / "coco",
    )

    coco = json.loads((dest / "train" / "_annotations.coco.json").read_text())
    # num_classes basis = len(categories); category id is yolo_class + 1.
    assert len(coco["categories"]) == 1
    assert coco["categories"][0]["id"] == 1
    assert coco["categories"][0]["name"] == "oggetto"
    assert len(coco["images"]) == 1
    assert len(coco["annotations"]) == 1
    ann = coco["annotations"][0]
    assert ann["category_id"] == 1
    # box: x=(0.5-0.25)*100=25, y=(0.5-0.25)*50=12.5, w=50, h=25
    assert ann["bbox"] == pytest.approx([25.0, 12.5, 50.0, 25.0], abs=1.0)
    assert coco["images"][0]["file_name"] == "a.png"
    assert (dest / "train" / "a.png").samefile(tmp_path / "train" / "images" / "a.png")
    # a missing test split is mirrored from valid
    assert (dest / "test" / "_annotations.coco.json").exists()
    assert (dest / "valid" / "a.png").samefile(tmp_path / "val" / "images" / "a.png")
    assert (dest / "test" / "a.png").samefile(tmp_path / "val" / "images" / "a.png")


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


def test_check_model_config_schema_invalid(tmp_path, monkeypatch, capsys):
    """A config with a typo'd key is refused before launching the task."""
    monkeypatch.setattr(cli, "DATA", tmp_path)
    (tmp_path / "C1" / "m1").mkdir(parents=True)
    (tmp_path / "C1" / "m1" / "config.yaml").write_text(
        "epoch: 5\nbatch: 4\n"  # typos: epochs/batch_size missing
        "lr: 0.001\nmodel:\n  num_classes: 2\n  input_shape: [64, 64, 3]\n"
    )
    ok = cli._check_model_config("C1", {"model": "m1", "type": "classification"})
    assert ok is False
    out = capsys.readouterr().out
    assert "invalid config.yaml" in out
    assert "epoch" in out and "did you mean" in out


def test_check_model_config_schema_valid(tmp_path, monkeypatch):
    """A schema-conforming config passes the gate."""
    monkeypatch.setattr(cli, "DATA", tmp_path)
    (tmp_path / "C1" / "m1").mkdir(parents=True)
    (tmp_path / "C1" / "m1" / "config.yaml").write_text(
        "epochs: 5\nbatch_size: 4\nlr: 0.001\n"
        "model:\n  num_classes: 2\n  input_shape: [64, 64, 3]\n"
    )
    assert cli._check_model_config("C1", {"model": "m1", "type": "classification"}) is True


def test_check_model_config_no_schema_type_passes(tmp_path, monkeypatch):
    """Types without a schema (anomaly_detection) skip validation."""
    monkeypatch.setattr(cli, "DATA", tmp_path)
    (tmp_path / "C1" / "m1").mkdir(parents=True)
    (tmp_path / "C1" / "m1" / "config.yaml").write_text("dataset:\n  name: custom\n")
    assert cli._check_model_config("C1", {"model": "m1", "type": "anomaly_detection"}) is True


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
    assert "st1_bobina" in out and "config.yaml not found" in out


def test_choose_model_by_name(tmp_path, monkeypatch):
    """choose_model(commessa, modello) resolves by name without prompting."""
    monkeypatch.setitem(config_paths.PATHS, "data", str(tmp_path))
    (tmp_path / "C9").mkdir()
    (tmp_path / "C9" / "ml_pipeline.yaml").write_text(
        "models:\n"
        "  - model: st1\n    type: classification\n"
        "  - model: st2\n    type: segmentation\n"
    )
    # input() must never be reached on the non-interactive path
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("prompt shown"))

    entry = model_selector.choose_model("C9", "st2")
    assert entry == {"model": "st2", "type": "segmentation"}
    # unknown name -> None (with a clear error), still no prompt
    assert model_selector.choose_model("C9", "nope") is None


def test_cmd_test_non_interactive_forwards_flags(tmp_path, monkeypatch):
    """`vision test <commessa> <modello> --flags` runs without any prompt and
    forwards the flags to the task script with the backend's conventions."""
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(cli, "DATA", tmp_path / "data")
    monkeypatch.setattr(
        cli.model_selector, "choose_model",
        lambda commessa, modello=None: {"model": modello, "type": "segmentation"},
    )
    monkeypatch.setattr(cli, "_check_model_config", lambda *a: True)
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("prompt shown"))
    captured = {}
    monkeypatch.setattr(
        cli.cli_utils, "run_in_env",
        lambda env, script, args, cwd=None: captured.update(env=env, args=list(args)) or 0,
    )

    cli.cmd_test("C9", "st2", conf_thres=0.4, model_file="best.ckpt",
                 input_size=[256, 256], mode="pytorch", device="cpu")

    args = captured["args"]
    assert captured["env"] == "segmentation"
    assert args[:2] == ["C9", "st2"]
    # segmentation uses --threshold; input size, model path and mode forwarded
    assert ["--threshold", "0.4"] == args[args.index("--threshold"):args.index("--threshold") + 2]
    assert ["--input-size", "256", "256"] == args[args.index("--input-size"):args.index("--input-size") + 3]
    assert ["--model-path", "best.ckpt"] == args[args.index("--model-path"):args.index("--model-path") + 2]
    assert ["--mode", "pytorch"] == args[args.index("--mode"):args.index("--mode") + 2]
    assert ["--device", "cpu"] == args[args.index("--device"):args.index("--device") + 2]


def test_cmd_test_non_interactive_defaults_skip_prompts(tmp_path, monkeypatch):
    """With modello given but no flags, defaults are used and nothing prompts."""
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(cli, "DATA", tmp_path / "data")
    monkeypatch.setattr(
        cli.model_selector, "choose_model",
        lambda commessa, modello=None: {"model": modello, "type": "object_detection"},
    )
    monkeypatch.setattr(cli, "_check_model_config", lambda *a: True)
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("prompt shown"))
    captured = {}
    monkeypatch.setattr(
        cli.cli_utils, "run_in_env",
        lambda env, script, args, cwd=None: captured.update(args=list(args)) or 0,
    )

    cli.cmd_test("C9", "st1")

    # no threshold/model-path/mode flags: task script defaults apply
    assert captured["args"][:2] == ["C9", "st1"]
    assert "--conf-thres" not in captured["args"]
    assert "--model-path" not in captured["args"]


def test_interactive_yolo_test_forwards_device_and_input_size(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(cli, "DATA", tmp_path / "data")
    monkeypatch.setattr(cli, "_discover_models", lambda *a: [])
    monkeypatch.setattr(cli.model_selector, "choose_model",
                        lambda *a: {"model": "st1", "type": "object_detection"})
    monkeypatch.setattr(cli, "_check_model_config", lambda *a: True)
    answers = iter(["", "384 640", "cuda"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    captured = {}
    monkeypatch.setattr(cli.cli_utils, "run_in_env",
                        lambda env, script, args, **kwargs: captured.update(args=list(args)) or 0)

    cli.cmd_test("C9")

    assert captured["args"][-4:] == ["384", "640", "--device", "cuda"]
    assert "--input-size" in captured["args"]


def test_exported_model_rejects_input_size_override(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(cli, "DATA", tmp_path / "data")
    monkeypatch.setattr(cli.model_selector, "choose_model",
                        lambda *a: {"model": "st1", "type": "object_detection"})
    monkeypatch.setattr(cli, "_check_model_config", lambda *a: True)
    with pytest.raises(SystemExit, match="embedded input shape"):
        cli.cmd_test("C9", "st1", model_file="model.onnx", input_size=[384, 640])


def test_openvino_export_uses_selected_run(tmp_path, monkeypatch):
    run_dir = tmp_path / "artifacts" / "C9" / "st1" / "runs" / "train_a"
    onnx_dir = run_dir / "onnx_models"
    onnx_dir.mkdir(parents=True)
    source = onnx_dir / "train_a.onnx"
    source.write_bytes(b"onnx")
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(cli.model_selector, "choose_model",
                        lambda *a: {"model": "st1", "type": "object_detection_rfdetr"})
    monkeypatch.setattr(cli, "_discover_models", lambda *a: [{
        "run_name": "train_a", "model_type": "object_detection_rfdetr",
        "checkpoint": str(run_dir / "models" / "best.pth"), "run_dir": run_dir,
    }])
    calls = []
    monkeypatch.setattr(cli, "_export_openvino_ir",
                        lambda *args: calls.append(args))

    cli.cmd_export_openvino("C9", "st1", run="train_a", precision="fp16")

    assert calls == [(source, run_dir / "openvino_models" / "train_a" / "train_a.xml",
                      "fp16", "object_detection_rfdetr", None)]


def test_openvino_export_creates_missing_standard_onnx(tmp_path, monkeypatch):
    run_dir = tmp_path / "artifacts" / "C9" / "st1" / "runs" / "train_a"
    onnx_dir = run_dir / "onnx_models"
    onnx_dir.mkdir(parents=True)
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(cli.model_selector, "choose_model",
                        lambda *a: {"model": "st1", "type": "object_detection_rfdetr"})
    monkeypatch.setattr(cli, "_discover_models", lambda *a: [{
        "run_name": "train_a", "model_type": "object_detection_rfdetr",
        "checkpoint": str(run_dir / "models" / "best.pth"), "run_dir": run_dir,
    }])
    exported = []

    def fake_export(env, script, args, **kwargs):
        exported.append((env, list(args)))
        (onnx_dir / "train_a.onnx").write_bytes(b"onnx")
        return 0

    monkeypatch.setattr(cli.cli_utils, "run_in_env", fake_export)
    converted = []
    monkeypatch.setattr(cli, "_export_openvino_ir", lambda *a: converted.append(a))

    cli.cmd_export_openvino("C9", "st1", precision="fp16")

    assert exported[0][0] == "object_detection_rfdetr"
    assert exported[0][1][-1] == str(run_dir / "models" / "best.pth")
    assert converted[0][0] == onnx_dir / "train_a.onnx"


@pytest.mark.parametrize("answers, expected_env, expected_model", [
    (["3", "atto", "fp16", ""], "object_detection_rfdetr", "atto"),
    (["2", "detection", "yolo11n", "fp16", ""], "object_detection", "yolo11n"),
])
def test_openvino_pretrained_menu_exports_model(tmp_path, monkeypatch,
                                               answers, expected_env, expected_model):
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path / "artifacts")
    replies = iter(answers)
    monkeypatch.setattr("builtins.input", lambda *_: next(replies))
    launched = []
    converted = []
    monkeypatch.setattr(cli.cli_utils, "run_in_env",
                        lambda env, script, args, **kw: launched.append((env, list(args))) or 0)
    monkeypatch.setattr(cli, "_export_openvino_ir",
                        lambda *args: converted.append(args))

    cli._export_openvino_interactive()

    assert launched[0][0] == expected_env
    assert launched[0][1][:2] == ["--pretrained", expected_model]
    stem = "rf-detr-atto" if expected_model == "atto" else "yolo11n"
    assert converted[0][1] == (tmp_path / "artifacts" / "pretrained" / "openvino_models"
                               / stem / f"{stem}.xml").resolve()


def test_openvino_int8_uses_explicit_calibration_folder(tmp_path, monkeypatch):
    images = tmp_path / "photos"
    images.mkdir()
    calls = []
    monkeypatch.setattr(cli.cli_utils, "run_in_env",
                        lambda env, script, args, **kw: calls.append((env, list(args))) or 0)

    cli._export_openvino_ir(tmp_path / "model.onnx", tmp_path / "model.xml",
                            "int8", "object_detection_rfdetr", images)

    assert [env for env, _ in calls] == ["openvino_env", "openvino_quant"]
    assert calls[1][1][calls[1][1].index("--val_dataset") + 1] == str(images)
    assert calls[1][1][calls[1][1].index("--output") + 1] == str(tmp_path / "model_int8.xml")


@pytest.mark.parametrize("backend_type, expected_device", [
    ("object_detection_rfdetr", ["--device", "auto"]),
    ("object_detection", []),
])
def test_demo_menu_runs_exported_openvino(tmp_path, monkeypatch,
                                         backend_type, expected_device):
    xml = tmp_path / "pretrained.xml"
    xml.touch()
    xml.with_suffix(".bin").touch()
    xml.with_suffix(".json").write_text(
        json.dumps({"backend": backend_type, "task": "detect",
                    "variant": "atto", "names": {"1": "person"}}), encoding="utf-8"
    )
    images = tmp_path / "images"
    images.mkdir()
    (images / "sample.jpg").touch()
    answers = iter(["3", str(xml), str(images), "auto"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path / "artifacts")
    launched = []
    monkeypatch.setattr(cli.cli_utils, "run_in_env",
                        lambda env, script, args, **kw: launched.append((env, list(args))) or 0)

    cli._demo_interactive()

    assert launched[0][0] == backend_type
    assert launched[0][1][launched[0][1].index("--model-path") + 1] == str(xml)
    if expected_device:
        assert launched[0][1][-2:] == expected_device
    else:
        assert "--device" not in launched[0][1]


def _train_env(monkeypatch, tmp_path, rc=0, model_type="classification"):
    """Common monkeypatching for cmd_train tests; returns the calls list."""
    monkeypatch.setattr(cli, "DATA", tmp_path)
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path / "artifacts")
    config = tmp_path / "C9" / "st1" / "config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("auto_split: {enabled: true}\n", encoding="utf-8")
    monkeypatch.setattr(
        cli.model_selector, "choose_model",
        lambda commessa, modello=None: {"model": modello or "st1", "type": model_type},
    )
    monkeypatch.setattr(cli, "_check_model_config", lambda *a: True)
    calls = []
    monkeypatch.setattr(
        cli.cli_utils, "run_in_env",
        lambda env, script, args, *, run_dir: calls.append(script.name) or rc,
    )
    return calls


def test_cmd_train_runs_evaluate_after_success(tmp_path, monkeypatch):
    calls = _train_env(monkeypatch, tmp_path, rc=0)
    cli.cmd_train("C9", "st1")
    assert calls == ["train.py", "evaluate.py"]


def test_cmd_train_skips_evaluate_on_failure(tmp_path, monkeypatch):
    calls = _train_env(monkeypatch, tmp_path, rc=1)
    with pytest.raises(SystemExit) as exc:
        cli.cmd_train("C9", "st1")
    assert exc.value.code == 1
    assert calls == ["train.py"]


def test_cmd_train_no_evaluate_flag(tmp_path, monkeypatch):
    calls = _train_env(monkeypatch, tmp_path, rc=0)
    cli.cmd_train("C9", "st1", evaluate_after=False)
    assert calls == ["train.py"]


def test_cmd_train_anomaly_has_no_evaluate(tmp_path, monkeypatch):
    calls = _train_env(monkeypatch, tmp_path, rc=0, model_type="anomaly_detection")
    cli.cmd_train("C9", "st1")
    assert calls == ["train.py"]  # no evaluate flow for anomaly: skipped silently


def test_cmd_demo_forwards_flags(tmp_path, monkeypatch):
    """`vision demo --backend rfdetr ...` picks the right env/script, no prompt."""
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("prompt shown"))
    captured = {}
    monkeypatch.setattr(
        cli.cli_utils, "run_in_env",
        lambda env, script, args, cwd=None: captured.update(
            env=env, script=script.name, args=list(args)) or 0,
    )

    cli.cmd_demo(images=str(tmp_path), task="segmentation", backend="rfdetr",
                 variant="small", conf=0.4)

    assert captured["env"] == "object_detection_rfdetr"
    assert captured["script"] == "demo.py"
    a = captured["args"]
    assert ["--variant", "small"] == a[a.index("--variant"):a.index("--variant") + 2]
    assert ["--task", "segmentation"] == a[a.index("--task"):a.index("--task") + 2]
    assert ["--conf", "0.4"] == a[a.index("--conf"):a.index("--conf") + 2]
    assert "--output" in a  # default output computed under artifacts/_demo


def test_cmd_demo_yolo_default_variant(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("prompt shown"))
    captured = {}
    monkeypatch.setattr(
        cli.cli_utils, "run_in_env",
        lambda env, script, args, cwd=None: captured.update(env=env, args=list(args)) or 0,
    )
    cli.cmd_demo(images=str(tmp_path), task="detection", backend="yolo", variant="yolo11n")
    assert captured["env"] == "object_detection"
    assert "yolo11n" in captured["args"]
    assert ["--task", "detection"] == captured["args"][captured["args"].index("--task"):][:2]


@pytest.mark.parametrize("task, variant", [("detection", "pico"), ("segmentation", "small")])
@pytest.mark.parametrize("ui", [False, True])
def test_interactive_rfdetr_demo_suggests_variants(tmp_path, monkeypatch, task, variant, ui):
    prompts = []
    task_choice = "1" if task == "detection" else "2"
    answers = iter(
        ["2", "2", task_choice, variant] if ui else
        [task_choice, "2", str(tmp_path), "", variant]
    )

    def input_answer(prompt):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", input_answer)
    captured = []
    if ui:
        monkeypatch.setattr(cli.cli_utils, "run_streamlit",
                            lambda env, app, args, **kwargs: captured.extend(args))
        cli.cmd_ui()
    else:
        monkeypatch.setattr(cli.cli_utils, "run_in_env",
                            lambda env, script, args: captured.extend(args))
        cli.cmd_demo()

    variant_prompt = prompts[-1]
    assert ("atto/femto/pico" in variant_prompt) == (task == "detection")
    assert "nano/small/medium/large" in variant_prompt
    assert captured[captured.index("--variant") + 1] == variant
    assert captured[captured.index("--task") + 1] == task


def test_cmd_demo_bad_images(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.cli_utils, "run_in_env",
                        lambda *a, **k: pytest.fail("should not launch"))
    cli.cmd_demo(images=str(tmp_path / "nope"), task="detection", backend="yolo",
                 variant="yolo11n")
    assert "Invalid images folder" in capsys.readouterr().out


def test_cmd_evaluate_forwards_flags(tmp_path, monkeypatch):
    """`vision evaluate <c> <m> --model-path --split` forwards to the script."""
    monkeypatch.setattr(cli, "DATA", tmp_path)
    monkeypatch.setattr(
        cli.model_selector, "choose_model",
        lambda commessa, modello=None: {"model": modello, "type": "classification"},
    )
    monkeypatch.setattr(cli, "_check_model_config", lambda *a: True)
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("prompt shown"))
    captured = {}
    monkeypatch.setattr(
        cli.cli_utils, "run_in_env",
        lambda env, script, args, cwd=None: captured.update(
            env=env, script=script, args=list(args)) or 0,
    )

    cli.cmd_evaluate("C9", "st1", model_file="best.pt", split="test")

    assert captured["env"] == "classification"
    assert captured["script"].name == "evaluate.py"
    assert captured["args"] == ["C9", "st1", "--model-path", "best.pt", "--split", "test"]


def test_cmd_evaluate_anomaly_explains_and_skips(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        cli.model_selector, "choose_model",
        lambda commessa, modello=None: {"model": modello, "type": "anomaly_detection"},
    )
    launched = []
    monkeypatch.setattr(cli.cli_utils, "run_in_env",
                        lambda *a, **k: launched.append(a) or 0)
    cli.cmd_evaluate("C9", "st1")
    assert launched == []
    assert "anomalib" in capsys.readouterr().out


def test_compare_model_type_mapping():
    import compare_utils
    # any YOLO version/size maps to object_detection (Ultralytics remaps yolov5n
    # -> yolov5nu internally, so plain names are accepted too)
    for m in ("yolo11n", "yolov8s", "yolov5n", "yolov5s", "yolov5m", "yolov9c"):
        assert compare_utils.model_type_for_backend(m) == "object_detection", m
    for m in ("yolo11n-seg", "yolov8n-seg", "yolov5s-seg"):
        assert compare_utils.model_type_for_backend(m) == "yolo_segmentation", m
    assert compare_utils.model_type_for_backend("rfdetr_nano") == "object_detection_rfdetr"
    assert compare_utils.model_type_for_backend("rfdetr_seg_nano") == "rfdetr_segmentation"


def test_compare_comparable_set():
    import compare_utils
    ok, task = compare_utils.is_comparable_set(["yolo11n", "rfdetr_nano"])
    assert ok and task == "detection"
    ok, task = compare_utils.is_comparable_set(["yolo11n-seg", "rfdetr_seg_nano"])
    assert ok and task == "segmentation"
    # mixing families is rejected
    assert compare_utils.is_comparable_set(["yolo11n", "rfdetr_seg_nano"])[0] is False
    assert compare_utils.is_comparable_set([])[0] is False


def test_compare_invalid_backend_reason():
    import compare_utils
    # YOLO segmentation exists only for v8/v11 — v5/v9/v10 -seg are rejected.
    assert compare_utils.invalid_backend_reason("yolov5n-seg") is not None
    assert compare_utils.invalid_backend_reason("yolov10s-seg") is not None
    # Valid YOLO seg families and plain detection models pass.
    assert compare_utils.invalid_backend_reason("yolo11n-seg") is None
    assert compare_utils.invalid_backend_reason("yolov8s-seg") is None
    assert compare_utils.invalid_backend_reason("yolov5n") is None
    # RF-DETR variants are validated elsewhere, never flagged here.
    assert compare_utils.invalid_backend_reason("rfdetr_seg_nano") is None


def test_compare_build_config_injects_shared_params(tmp_path):
    import compare_utils
    templates = Path(__file__).parent.parent.parent / "data" / "templates"
    cfg = compare_utils.build_backend_config(
        "object_detection_rfdetr", "rfdetr_nano",
        {"names": {0: "a", 1: "b"}}, "cmp_rfdetr_nano", templates,
        epochs=7, seed=99,
    )
    assert cfg["model"] == "rfdetr_nano"
    assert cfg["run_name"] == "cmp_rfdetr_nano"
    assert cfg["names"] == {0: "a", 1: "b"} and cfg["nc"] == 2
    assert cfg["epochs"] == 7
    assert cfg["auto_split"]["seed"] == 99 and cfg["auto_split"]["enabled"] is True


def test_compare_shared_epochs_override_template_default():
    # A fair comparison needs the SAME epochs for every backend: the shared value
    # must override each template's own default (YOLO 2 vs RF-DETR 50), otherwise
    # e.g. YOLO trains 2 epochs while RF-DETR trains 50.
    import compare_utils
    templates = Path(__file__).parent.parent.parent / "data" / "templates"
    base = {"names": {0: "a"}}
    yolo = compare_utils.build_backend_config(
        "object_detection", "yolov5n", base, "cmp_yolov5n", templates, epochs=30)
    rfdetr = compare_utils.build_backend_config(
        "object_detection_rfdetr", "rfdetr_nano", base, "cmp_rfdetr_nano", templates, epochs=30)
    assert yolo["epochs"] == 30 and rfdetr["epochs"] == 30


def test_compare_table_and_verdict():
    import compare_utils
    results = [
        {"backend": "yolo11n", "mAP50": 0.80, "mAP50_95": 0.55, "ms_per_image": 10.0, "size_mb": 5.0},
        {"backend": "rfdetr_nano", "mAP50": 0.90, "mAP50_95": 0.65, "ms_per_image": 30.0, "size_mb": 110.0},
    ]
    table = compare_utils.render_table("detection", "1230", "st1", results)
    assert "yolo11n" in table and "rfdetr_nano" in table and "mAP50-95" in table
    v = compare_utils.verdict(results)
    # rfdetr is more accurate but slower/larger -> trade-off sentence names both
    assert "rfdetr_nano" in v and "yolo11n" in v
    assert "3.0x slower" in v and "22.0x larger" in v


def test_mask_class_binary_masks_binary():
    np = pytest.importorskip("numpy")
    import mask_to_polygon
    # Binary mask {0, 255}: one foreground class (0), the background is dropped.
    mask = np.zeros((10, 10), dtype="uint8")
    mask[2:5, 2:5] = 255
    pairs = mask_to_polygon.class_binary_masks(mask)
    assert len(pairs) == 1
    cls, bm = pairs[0]
    assert cls == 0
    assert bm.sum() == 9  # the 3x3 foreground block
    # An all-background mask yields no classes.
    assert mask_to_polygon.class_binary_masks(np.zeros((4, 4), dtype="uint8")) == []


def test_mask_class_binary_masks_multiclass():
    np = pytest.importorskip("numpy")
    import mask_to_polygon
    # Label-mask palette: values 1 and 2 -> classes 0 and 1 (value 3 absent).
    mask = np.zeros((10, 10), dtype="uint8")
    mask[0:2, 0:2] = 1
    mask[5:7, 5:7] = 2
    pairs = mask_to_polygon.class_binary_masks(mask, class_values=[1, 2, 3])
    assert [cls for cls, _ in pairs] == [0, 1]  # class 2 (value 3) not present


def test_mask_to_yolo_lines_and_convert(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    import mask_to_polygon
    from PIL import Image

    # A 100x100 mask with a single 40x40 foreground square -> one polygon, class 0.
    mask = np.zeros((100, 100), dtype="uint8")
    mask[30:70, 30:70] = 255
    lines = mask_to_polygon.mask_to_yolo_lines(mask)
    assert len(lines) == 1
    parts = lines[0].split()
    assert parts[0] == "0"
    coords = [float(x) for x in parts[1:]]
    assert len(coords) >= 6 and len(coords) % 2 == 0  # >=3 (x,y) points
    assert all(0.0 <= c <= 1.0 for c in coords)       # normalised

    # End-to-end folder conversion: image + mask -> one .txt with a polygon,
    # plus an image without a mask -> an empty (negative) label.
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    Image.fromarray(mask).save(tmp_path / "masks" / "a.png")
    Image.new("RGB", (100, 100)).save(tmp_path / "images" / "a.png")
    Image.new("RGB", (100, 100)).save(tmp_path / "images" / "b.png")  # no mask
    stats = mask_to_polygon.convert_dataset(
        tmp_path / "images", tmp_path / "masks", tmp_path / "labels")
    assert stats == {"images": 2, "written": 2, "polygons": 1, "empty": 1}
    assert (tmp_path / "labels" / "a.txt").read_text().strip().startswith("0 ")
    assert (tmp_path / "labels" / "b.txt").read_text() == ""


def test_set_names_nc(tmp_path):
    import yaml as _yaml
    cfg = tmp_path / "config.yaml"
    cfg.write_text("names:\n  0: oggetto\nnc: 1\nmodel: keep\n")
    cli._set_names_nc(cfg, {0: "classe_0", 1: "classe_1"})
    data = _yaml.safe_load(cfg.read_text())
    assert data["nc"] == 2
    assert data["names"] == {0: "classe_0", 1: "classe_1"}
    assert data["model"] == "keep"  # other fields untouched


def test_convert_masks_scaffold_iseg_project(tmp_path, monkeypatch):
    import yaml as _yaml
    monkeypatch.setattr(cli, "DATA", tmp_path)

    # Source semantic-seg project with two images (+ a non-image to be skipped).
    src_imgs = tmp_path / "1722" / "st1-seg" / "dataset" / "images"
    src_imgs.mkdir(parents=True)
    (src_imgs / "a.png").write_bytes(b"img-a")
    (src_imgs / "b.jpg").write_bytes(b"img-b")
    (src_imgs / "notes.txt").write_text("skip me")

    def fake_scaffold(commessa, target, ptype):
        cfg = tmp_path / commessa / target / "config.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text("names:\n  0: oggetto\nnc: 1\nmodel: yolo11s-seg\n")
        return [f"[OK] scaffold {target} ({ptype})"]
    monkeypatch.setattr(cli.create_project, "scaffold_project", fake_scaffold)

    labels_dir = cli._scaffold_iseg_project(
        "1722", "st1-seg", "st1-iseg", "yolo_segmentation", n_classes=1)

    # Returns the destination labels dir (where the converter should write).
    assert labels_dir == tmp_path / "1722" / "st1-iseg" / "dataset" / "labels"
    # Only real images are copied.
    dst_imgs = tmp_path / "1722" / "st1-iseg" / "dataset" / "images"
    assert {p.name for p in dst_imgs.iterdir()} == {"a.png", "b.jpg"}
    # Single class keeps the default name; other config fields survive.
    cfg = _yaml.safe_load((tmp_path / "1722" / "st1-iseg" / "config.yaml").read_text())
    assert cfg["nc"] == 1 and cfg["names"] == {0: "object"}
    assert cfg["model"] == "yolo11s-seg"

    # Multi-class -> generated classe_0..N-1 names.
    monkeypatch.setattr(cli.create_project, "scaffold_project", fake_scaffold)
    cli._scaffold_iseg_project("1722", "st1-seg", "st1-multi",
                               "rfdetr_segmentation", n_classes=3)
    cfg2 = _yaml.safe_load((tmp_path / "1722" / "st1-multi" / "config.yaml").read_text())
    assert cfg2["nc"] == 3
    assert cfg2["names"] == {0: "class_0", 1: "class_1", 2: "class_2"}


def test_pretrained_cache_cwd(tmp_path, monkeypatch):
    import os

    import pretrained_cache
    cache = tmp_path / "cache"
    monkeypatch.setitem(pretrained_cache.PATHS, "pretrained", str(cache))

    prev = os.getcwd()
    with pretrained_cache.cache_cwd() as c:
        # Inside the context the CWD is the (auto-created) cache dir.
        assert c == cache and cache.is_dir()
        assert Path(os.getcwd()) == cache
    # The working directory is always restored on exit.
    assert os.getcwd() == prev


def test_pretrained_cache_cwd_restores_on_error(tmp_path, monkeypatch):
    import os

    import pretrained_cache
    monkeypatch.setitem(pretrained_cache.PATHS, "pretrained", str(tmp_path / "cache"))
    prev = os.getcwd()
    with pytest.raises(RuntimeError):
        with pretrained_cache.cache_cwd():
            raise RuntimeError("boom")
    assert os.getcwd() == prev  # restored even when the body raises


def test_infer_model_type():
    yolo = Path("models/run/weights/best.pt")
    rfdetr = Path("models/run/checkpoint_best_total.pth")
    # Detection family: .pt = Ultralytics, .pth = RF-DETR.
    assert cli._infer_model_type("object_detection", yolo) == "object_detection"
    assert cli._infer_model_type("object_detection", rfdetr) == "object_detection_rfdetr"
    # Instance-seg family likewise.
    assert cli._infer_model_type("rfdetr_segmentation", yolo) == "yolo_segmentation"
    assert cli._infer_model_type("yolo_segmentation", rfdetr) == "rfdetr_segmentation"
    # Single-backend families keep the project type regardless of extension.
    assert cli._infer_model_type("segmentation", rfdetr) == "segmentation"
    assert cli._infer_model_type("classification", yolo) == "classification"


def test_discover_and_select_models(tmp_path, monkeypatch):
    import os
    import time
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)

    models = tmp_path / "1942" / "obj" / "models"
    ck_norm = models / "1942_obj" / "weights" / "best.pt"          # normal YOLO training
    ck_yolo = models / "cmp_yolov5n" / "weights" / "best.pt"       # compare YOLO
    ck_rf = models / "cmp_rfdetr_nano" / "checkpoint_best_total.pth"  # compare RF-DETR
    (models / "cmp_empty").mkdir(parents=True, exist_ok=True)      # no checkpoint -> skipped
    for c in (ck_norm, ck_yolo, ck_rf):
        c.parent.mkdir(parents=True, exist_ok=True)
        c.write_bytes(b"x")
    # Make cmp_rfdetr_nano the newest so it sorts first.
    now = time.time()
    os.utime(ck_norm, (now - 30, now - 30))
    os.utime(ck_yolo, (now - 20, now - 20))
    os.utime(ck_rf, (now - 10, now - 10))

    # An ONNX next to a run is picked up; runs without one report None.
    onnx_rf = tmp_path / "1942" / "obj" / "onnx_models" / "cmp_rfdetr_nano_best.onnx"
    onnx_rf.parent.mkdir(parents=True, exist_ok=True)
    onnx_rf.write_bytes(b"o")

    runs = cli._discover_models("1942", "obj", "object_detection")
    # All three checkpoints found, newest first, backend inferred from extension.
    assert [r["run_name"] for r in runs] == ["cmp_rfdetr_nano", "cmp_yolov5n", "1942_obj"]
    assert runs[0]["model_type"] == "object_detection_rfdetr"
    assert runs[0]["onnx"] == str(onnx_rf)
    assert runs[1]["model_type"] == "object_detection"
    assert runs[1]["onnx"] is None

    # --run matches by substring; returns the run dict.
    sel = cli._select_run(runs, "obj", "rfdetr_nano", True)
    assert sel["model_type"] == "object_detection_rfdetr" and sel["checkpoint"] == str(ck_rf)
    # Unknown run, or non-interactive without --run, -> no selection.
    assert cli._select_run(runs, "obj", "nope", True) is None
    assert cli._select_run(runs, "obj", None, True) is None
    # A project with no models/ -> nothing to select.
    assert cli._discover_models("1942", "other", "object_detection") == []
    assert cli._select_run([], "obj", "rfdetr_nano", True) is None

    # Interactive: Enter picks the newest (default = 1).
    monkeypatch.setattr("builtins.input", lambda *a, **k: "")
    assert cli._select_run(runs, "obj", None, False)["run_name"] == "cmp_rfdetr_nano"
    # Interactive: explicit choice of the 2nd entry.
    monkeypatch.setattr("builtins.input", lambda *a, **k: "2")
    assert cli._select_run(runs, "obj", None, False)["run_name"] == "cmp_yolov5n"
    # A single model is returned without prompting.
    assert cli._select_run(runs[:1], "obj", None, False)["run_name"] == "cmp_rfdetr_nano"


def test_discover_models_flat_layout(tmp_path, monkeypatch):
    # Classification / SMP segmentation store a flat checkpoint file in models/
    # (not a run sub-dir), and their ONNX is named <name>.onnx (no _best).
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)
    models = tmp_path / "1870" / "st1" / "models"
    onnx = tmp_path / "1870" / "st1" / "onnx_models"
    models.mkdir(parents=True)
    onnx.mkdir(parents=True)
    (models / "4_224_224_3_20260101.pt").write_bytes(b"x")
    (onnx / "4_224_224_3_20260101.onnx").write_bytes(b"o")

    runs = cli._discover_models("1870", "st1", "classification")
    assert len(runs) == 1
    r = runs[0]
    assert r["run_name"] == "4_224_224_3_20260101"
    assert r["model_type"] == "classification"          # single-backend family
    assert r["onnx"] == str(onnx / "4_224_224_3_20260101.onnx")  # <name>.onnx found


def test_onnx_testable_backends():
    # ONNX testing covers every backend except RF-DETR *segmentation* (masks).
    for t in ("object_detection", "yolo_segmentation", "segmentation",
              "classification", "object_detection_rfdetr"):
        assert t in cli._ONNX_TESTABLE
    assert "rfdetr_segmentation" not in cli._ONNX_TESTABLE
    # OpenVINO testing covers classification, RF-DETR detection, YOLO and SMP seg.
    for t in ("classification", "object_detection_rfdetr", "object_detection",
              "yolo_segmentation", "segmentation"):
        assert t in cli._OPENVINO_TESTABLE
    assert "rfdetr_segmentation" not in cli._OPENVINO_TESTABLE


def test_find_onnx_naming(tmp_path):
    (tmp_path / "run_a_best.onnx").write_bytes(b"o")   # YOLO/RF-DETR convention
    (tmp_path / "run_b.onnx").write_bytes(b"o")        # classification convention
    assert cli._find_onnx(tmp_path, "run_a") == str(tmp_path / "run_a_best.onnx")
    assert cli._find_onnx(tmp_path, "run_b") == str(tmp_path / "run_b.onnx")
    assert cli._find_onnx(tmp_path, "missing") is None


def test_find_openvino_naming(tmp_path):
    # IR lives in openvino_models/<stem>/<stem>.xml with the ONNX stem.
    (tmp_path / "run_a_best").mkdir()
    (tmp_path / "run_a_best" / "run_a_best.xml").write_bytes(b"x")
    (tmp_path / "run_b").mkdir()
    (tmp_path / "run_b" / "run_b.xml").write_bytes(b"x")
    assert cli._find_openvino(tmp_path, "run_a") == str(tmp_path / "run_a_best" / "run_a_best.xml")
    assert cli._find_openvino(tmp_path, "run_b") == str(tmp_path / "run_b" / "run_b.xml")
    assert cli._find_openvino(tmp_path, "missing") is None


def test_discover_models_reports_openvino(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)
    root = tmp_path / "1870" / "st1"
    ckpt = root / "models" / "m1.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"x")
    ir = root / "openvino_models" / "m1" / "m1.xml"
    ir.parent.mkdir(parents=True)
    ir.write_bytes(b"x")
    runs = cli._discover_models("1870", "st1", "classification")
    assert runs[0]["openvino"] == str(ir)
    assert runs[0]["onnx"] is None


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


def test_task_env_prepends_venv_scripts_to_path(monkeypatch, tmp_path):
    import os
    # With a task interpreter, its dir (the venv Scripts/bin) leads PATH so
    # console scripts bundled in that venv (dvc, mo, ...) resolve without
    # activating the venv. Without an interpreter, PATH is left untouched.
    monkeypatch.setenv("PATH", "/usr/bin")
    venv_python = tmp_path / ".venv" / "Scripts" / "python.exe"
    env = cli_utils._task_env(venv_python)
    assert env["PATH"].split(os.pathsep)[0] == str(venv_python.parent)
    assert "/usr/bin" in env["PATH"]
    assert cli_utils._task_env()["PATH"] == "/usr/bin"  # unchanged when no venv


# ---------------------------------------------------------------------------
# Command registry (single source of truth for subcommands + interactive menu)
# ---------------------------------------------------------------------------

def test_command_registry_is_coherent():
    # Names and menu keys are unique; every command maps to a callable handler.
    names = [c.name for c in cli.COMMANDS]
    keys = [c.menu_key for c in cli.COMMANDS]
    assert len(names) == len(set(names)), "nomi comando duplicati"
    assert len(keys) == len(set(keys)), "menu key duplicate"
    for c in cli.COMMANDS:
        assert callable(c.run) and callable(c.handler)
        assert callable(c.menu_handler or c.handler)


def test_backend_export_scripts_exist():
    # Every declared export.py must exist on disk; anomaly has no dedicated export.
    for name, be in backends.REGISTRY.items():
        if be.export is not None:
            assert be.export_path.exists(), f"{name}: export script mancante ({be.export_path})"
    assert backends.REGISTRY["anomaly_detection"].export is None


def test_backend_predictor_scripts_exist():
    # Every task (including anomaly) has a predictor.py backing the Streamlit UI.
    for name, be in backends.REGISTRY.items():
        assert be.predictor is not None, f"{name}: manca il predictor"
        assert be.predictor_path.exists(), f"{name}: predictor mancante ({be.predictor_path})"


def test_compare_keeps_run_config_and_metrics_isolated(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    artifacts = tmp_path / "artifacts"
    project_dir = data / "smoke" / "model"
    labels = project_dir / "dataset" / "labels"
    labels.mkdir(parents=True)
    (labels / "sample.txt").touch()
    config = project_dir / "config.yaml"
    config.write_text("model: yolo11n\n", encoding="utf-8")
    metrics = artifacts / "smoke" / "model" / "metrics" / "metrics.json"
    metrics.parent.mkdir(parents=True)
    metrics.write_text("original metrics", encoding="utf-8")
    monkeypatch.setattr(cli, "DATA", data)
    monkeypatch.setattr(cli, "ARTIFACTS", artifacts)
    monkeypatch.setattr(cli, "TEMPLATES", SCRIPTS_PATH.parents[1] / "data" / "templates")
    monkeypatch.setattr(cli.model_selector, "choose_model",
                        lambda *args: {"model": "model", "type": "object_detection"})
    seen = []

    def run_backend(env, script, args, *, run_dir):
        assert config.read_text(encoding="utf-8") == "model: yolo11n\n"
        assert metrics.read_text(encoding="utf-8") == "original metrics"
        saved = cli.yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        assert saved["auto_split"]["enabled"]
        checkpoint = run_dir / "models" / "weights" / "best.pt"
        if script.name == "train.py":
            seen.append(run_dir)
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")
        else:
            assert args[2:] == ["--model-path", str(checkpoint)]
            report = run_dir / "metrics" / "metrics.json"
            report.parent.mkdir()
            report.write_text(json.dumps({"metrics": {"mAP50": len(seen) / 10}}), encoding="utf-8")
        return 0

    monkeypatch.setattr(cli.cli_utils, "run_in_env", run_backend)
    for _ in range(2):
        cli.cmd_compare("smoke", "model", backends_arg="yolo11n,yolov8n", epochs=1)

    assert len(set(seen)) == 4
    project_artifacts = artifacts / "smoke" / "model"
    reports = sorted(project_artifacts.glob("compare/*/comparison.json"))
    assert len(reports) == 2
    assert {row["mAP50"] for report in reports
            for row in json.loads(report.read_text(encoding="utf-8"))["results"]} == {0.1, 0.2, 0.3, 0.4}
    cli.cmd_info("smoke", "model")
    output = capsys.readouterr().out
    assert f"Config: {config}" in output
    assert all(f"Run {run_dir.name}:" in output for run_dir in seen)


def test_discover_rf_detr_checkpoints_in_existing_and_new_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)
    runs_dir = tmp_path / "smoke" / "model" / "runs"
    expected = {}
    for name in ("train_old", "train_new"):
        run_dir = runs_dir / name
        models_dir = run_dir / "models"
        checkpoint_dir = models_dir / name if name == "train_old" else models_dir
        checkpoint_dir.mkdir(parents=True)
        (run_dir / "config.yaml").touch()
        checkpoint = checkpoint_dir / "checkpoint_best_total.pth"
        checkpoint.touch()
        expected[name] = str(checkpoint)

    runs = cli._discover_models("smoke", "model", "object_detection_rfdetr")
    assert {run["run_name"]: run["checkpoint"] for run in runs} == expected


def test_menu_keys_are_contiguous_from_one():
    keys = sorted(int(c.menu_key) for c in cli.COMMANDS)
    assert keys == list(range(1, len(keys) + 1))


def test_menu_text_lists_every_command():
    menu = cli._render_menu()
    for c in cli.COMMANDS:
        assert f"{c.menu_key}. {c.menu_label}" in menu
    assert "0. Exit" in menu


def test_build_parser_accepts_every_command():
    # Each command name is a valid subcommand and parses to itself.
    parser = cli.build_parser()
    for c in cli.COMMANDS:
        # `new` is the only command with required positionals.
        extra = ["x", "y", "classification"] if c.name == "new" else []
        assert parser.parse_args([c.name, *extra]).command == c.name


def test_test_command_parses_its_flags():
    # Spot-check the richest command: the dest names the dispatch relies on.
    args = cli.build_parser().parse_args(
        ["test", "9", "st1", "--threshold", "0.4", "--onnx", "--run", "rfdetr_nano"]
    )
    assert args.command == "test"
    assert args.conf_thres == 0.4 and args.use_onnx is True
    assert args.run == "rfdetr_nano" and args.modello == "st1"
