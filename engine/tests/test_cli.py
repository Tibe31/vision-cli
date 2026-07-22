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
    monkeypatch.setattr("builtins.input", lambda *_: "s")  # confirm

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
    # the image is actually copied next to the annotations
    assert (dest / "train" / "a.png").exists()
    # a missing test split is mirrored from valid
    assert (dest / "test" / "_annotations.coco.json").exists()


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
    assert "config.yaml non valido" in out
    assert "epoch" in out and "forse intendevi" in out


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
    assert "st1_bobina" in out and "config.yaml non trovato" in out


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
                 input_size=[256, 256], mode="onnx")

    args = captured["args"]
    assert captured["env"] == "segmentation"
    assert args[:2] == ["C9", "st2"]
    # segmentation uses --threshold; input size, model path and mode forwarded
    assert ["--threshold", "0.4"] == args[args.index("--threshold"):args.index("--threshold") + 2]
    assert ["--input-size", "256", "256"] == args[args.index("--input-size"):args.index("--input-size") + 3]
    assert ["--model-path", "best.ckpt"] == args[args.index("--model-path"):args.index("--model-path") + 2]
    assert ["--mode", "onnx"] == args[args.index("--mode"):args.index("--mode") + 2]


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


def _train_env(monkeypatch, tmp_path, rc=0, model_type="classification"):
    """Common monkeypatching for cmd_train tests; returns the calls list."""
    monkeypatch.setattr(cli, "DATA", tmp_path)
    monkeypatch.setattr(
        cli.model_selector, "choose_model",
        lambda commessa, modello=None: {"model": modello or "st1", "type": model_type},
    )
    monkeypatch.setattr(cli, "_check_model_config", lambda *a: True)
    calls = []
    monkeypatch.setattr(
        cli.cli_utils, "run_in_env",
        lambda env, script, args, cwd=None: calls.append(script.name) or rc,
    )
    return calls


def test_cmd_train_runs_evaluate_after_success(tmp_path, monkeypatch):
    calls = _train_env(monkeypatch, tmp_path, rc=0)
    cli.cmd_train("C9", "st1")
    assert calls == ["train.py", "evaluate.py"]


def test_cmd_train_skips_evaluate_on_failure(tmp_path, monkeypatch):
    calls = _train_env(monkeypatch, tmp_path, rc=1)
    cli.cmd_train("C9", "st1")
    assert calls == ["train.py"]  # failed training: no evaluation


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


def test_cmd_demo_bad_images(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.cli_utils, "run_in_env",
                        lambda *a, **k: pytest.fail("should not launch"))
    cli.cmd_demo(images=str(tmp_path / "nope"), task="detection", backend="yolo",
                 variant="yolo11n")
    assert "Cartella immagini non valida" in capsys.readouterr().out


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
    assert "3.0x piu' lento" in v and "22.0x piu' grande" in v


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
