"""Unit tests for the per-task config.yaml schemas (scripts/config_schemas.py)."""

import sys
from pathlib import Path

import pytest
import yaml

SCRIPTS_PATH = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH))

from config_schemas import SCHEMAS, validate_config  # noqa: E402

TEMPLATES = Path(__file__).parent.parent.parent / "data" / "templates"


def _load_template(model_type: str) -> dict:
    raw = (TEMPLATES / model_type / "config.yaml").read_text(encoding="utf-8")
    raw = raw.replace("__modello__", "st1").replace("__commessa__", "1230")
    return yaml.safe_load(raw)


# ---------------------------------------------------------------------------
# Templates are the reference configs: every one must pass its own schema.
# This also pins templates and schemas together — if a template gains a key
# the schema doesn't know (or vice versa), this test fails.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_type", sorted(SCHEMAS))
def test_template_validates(model_type):
    errors = validate_config(model_type, _load_template(model_type))
    assert errors == [], f"invalid template {model_type}: {errors}"


# `patience` is the shared early-stopping knob: it must be accepted by every
# trainable task, so a user can set it the same way everywhere.
@pytest.mark.parametrize("model_type", [
    "classification", "object_detection", "yolo_segmentation",
    "object_detection_rfdetr", "rfdetr_segmentation",
])
def test_patience_accepted_at_top_level(model_type):
    cfg = _load_template(model_type)
    cfg["patience"] = 5
    assert validate_config(model_type, cfg) == []


def test_patience_accepted_in_segmentation_training_block():
    cfg = _load_template("segmentation")
    cfg["training"]["patience"] = 5
    assert validate_config("segmentation", cfg) == []


def test_patience_rejects_negative():
    cfg = _load_template("classification")
    cfg["patience"] = -1
    assert any("patience" in e for e in validate_config("classification", cfg))


def test_anomaly_detection_is_skipped():
    # anomalib owns/validates its own config: anything passes here.
    assert validate_config("anomaly_detection", {"whatever": 1}) == []
    assert validate_config("unknown_type", {}) == []


# ---------------------------------------------------------------------------
# Failure modes: the exact bug classes the schemas exist to kill.
# ---------------------------------------------------------------------------

def test_typo_key_is_rejected_with_suggestion():
    cfg = _load_template("classification")
    cfg["epoch"] = cfg.pop("epochs")  # classic silent-typo scenario
    errors = validate_config("classification", cfg)
    assert len(errors) == 2  # unknown 'epoch' + missing 'epochs'
    joined = " | ".join(errors)
    assert "epoch" in joined and "epochs" in joined
    assert "did you mean" in joined


def test_wrong_type_is_rejected():
    cfg = _load_template("classification")
    cfg["lr"] = "abc"
    errors = validate_config("classification", cfg)
    assert any(e.startswith("lr:") for e in errors)


def test_nested_error_has_dotted_path():
    cfg = _load_template("classification")
    cfg["model"]["input_shape"] = [416, 416]  # missing channel
    errors = validate_config("classification", cfg)
    assert any(e.startswith("model.input_shape:") for e in errors)


def test_segmentation_input_size_multiple_of_32():
    cfg = _load_template("segmentation")
    cfg["model"]["input_size"] = [100, 128]
    errors = validate_config("segmentation", cfg)
    assert any("multiples of 32" in e for e in errors)


def test_rfdetr_unknown_variant():
    cfg = _load_template("object_detection_rfdetr")
    cfg["model"] = "rfdetr_gigantic"
    errors = validate_config("object_detection_rfdetr", cfg)
    assert any("unknown RF-DETR variant" in e for e in errors)
    # resolution divisibility is validated by RF-DETR at train time (the divisor
    # is variant-specific), not by the schema — a positive value passes here.
    cfg = _load_template("object_detection_rfdetr")
    cfg["resolution"] = 300
    assert validate_config("object_detection_rfdetr", cfg) == []


def test_rfdetr_segmentation_variant_accepted():
    # the seg variants validate under the shared RFDETR schema
    cfg = _load_template("rfdetr_segmentation")
    assert validate_config("rfdetr_segmentation", cfg) == []
    cfg["model"] = "rfdetr_seg_large"
    assert validate_config("rfdetr_segmentation", cfg) == []


def test_od_nc_names_mismatch():
    cfg = _load_template("object_detection")
    cfg["names"] = {0: "a", 1: "b"}
    cfg["nc"] = 3
    errors = validate_config("object_detection", cfg)
    assert any("'names' contains 2" in e for e in errors)


def test_negative_values_rejected():
    cfg = _load_template("object_detection")
    cfg["epochs"] = 0
    cfg["batch"] = -4
    errors = validate_config("object_detection", cfg)
    assert len(errors) == 2
