"""Tests for the declarative albumentations pipeline builder.

The point of the declarative format is that a bad entry fails *loudly and early*
instead of being silently dropped — which is what happened before, when the
`albumentations:` section of a config was never read at all. These tests pin that
contract against the installed albumentations version.
"""

import sys
from pathlib import Path

SCRIPTS_PATH = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH))

import albumentations as A
import pytest
from albumentations_builder import (
    AugmentationConfigError,
    build_transforms,
    contains_spatial,
    describe,
)


def test_builds_a_flat_pipeline():
    transforms = build_transforms([
        {"name": "ToGray", "p": 0.2},
        {"name": "GaussianBlur", "blur_limit": [3, 7], "p": 0.1},
    ])
    assert [type(t).__name__ for t in transforms] == ["ToGray", "GaussianBlur"]
    assert describe(transforms) == "ToGray, GaussianBlur"


def test_parameters_reach_the_transform():
    (transform,) = build_transforms([{"name": "ToGray", "p": 0.37}])
    assert transform.p == 0.37


def test_nested_container():
    (one_of,) = build_transforms([{
        "name": "OneOf",
        "p": 0.8,
        "transforms": [
            {"name": "RandomBrightnessContrast", "p": 0.6},
            {"name": "RandomGamma", "p": 0.4},
        ],
    }])
    assert isinstance(one_of, A.OneOf)
    assert [type(t).__name__ for t in one_of.transforms] == [
        "RandomBrightnessContrast", "RandomGamma"]


def test_empty_config_is_not_an_error():
    assert build_transforms(None) == []
    assert build_transforms([]) == []


# --- the failure modes this format exists to make visible -------------------

def test_unknown_transform_name_raises():
    with pytest.raises(AugmentationConfigError, match="unknown albumentations transform"):
        build_transforms([{"name": "DefinitelyNotATransform"}])


def test_entry_without_name_raises():
    with pytest.raises(AugmentationConfigError, match="without a 'name' key"):
        build_transforms([{"p": 0.5}])


def test_mistyped_parameter_raises_instead_of_being_dropped():
    # albumentations only emits a UserWarning for unknown kwargs and ignores them;
    # a silently ignored parameter is exactly the bug class being removed here.
    with pytest.raises(AugmentationConfigError, match="not valid for transform"):
        build_transforms([{"name": "ToGray", "definitely_not_a_param": 1}])


def test_container_without_children_raises():
    with pytest.raises(AugmentationConfigError, match="non-empty 'transforms'"):
        build_transforms([{"name": "OneOf", "p": 0.5}])


def test_non_list_config_raises():
    with pytest.raises(AugmentationConfigError, match="must be a list"):
        build_transforms({"name": "ToGray"})


# --- spatial detection: drives whether boxes/masks are safe -----------------

def test_image_only_pipeline_is_not_spatial():
    assert contains_spatial(build_transforms([
        {"name": "ToGray", "p": 1.0},
        {"name": "GaussianBlur", "p": 1.0},
    ])) is False


def test_geometry_changing_transform_is_spatial():
    assert contains_spatial(build_transforms([{"name": "HorizontalFlip", "p": 1.0}])) is True


def test_spatial_detection_looks_inside_containers():
    nested = build_transforms([{
        "name": "OneOf",
        "transforms": [{"name": "ToGray"}, {"name": "HorizontalFlip"}],
    }])
    assert contains_spatial(nested) is True


# --- the segmentation guard ------------------------------------------------
# Ultralytics' albumentations step updates boxes only ("TODO: add supports of
# segments"), so a geometry-changing transform silently desyncs the polygons.
# The check runs before Ultralytics is even imported, so it is testable here.

sys.path.insert(0, str(SCRIPTS_PATH / "object_detection"))
from albumentations_patch import UltralyticsPatchError, apply  # noqa: E402


def test_spatial_transform_is_refused_for_segmentation_models():
    with pytest.raises(UltralyticsPatchError, match="silently corrupted"):
        apply([{"name": "HorizontalFlip", "p": 0.5}], segmentation=True)


def test_image_only_transforms_are_allowed_for_segmentation_models(monkeypatch):
    # Stop before the Ultralytics import: this asserts the guard lets it through.
    called = {}

    def fake_import(name, *args, **kwargs):
        called["reached_ultralytics"] = True
        raise ImportError("ultralytics not installed in this env")

    monkeypatch.setattr("builtins.__import__", fake_import)
    with pytest.raises(ImportError):
        apply([{"name": "ToGray", "p": 0.5}], segmentation=True)
    assert called["reached_ultralytics"]


def test_empty_config_is_a_no_op():
    assert apply([], segmentation=True) == ""
    assert apply(None, segmentation=False) == ""
