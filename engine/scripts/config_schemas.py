"""Per-task pydantic schemas for the project ``config.yaml`` files.

The configs used to be read with ``config.get(key, default)`` scattered across
the task scripts: a typo (``epoch`` instead of ``epochs``) or a wrong type was
silently ignored and the run proceeded with defaults — the worst failure mode,
because the user believes they changed something. These schemas make every
config error **explicit and immediate**: the CLI validates the config *before*
provisioning/launching the task environment (see ``cli._check_model_config``)
and refuses to start with a clear, path-qualified message. Unknown keys are
rejected (``extra="forbid"``) with a "did you mean" suggestion.

``anomaly_detection`` is intentionally NOT covered: its config is anomalib's
own OmegaConf schema, owned and validated by the library — duplicating it here
would drift out of sync.

Requires pydantic (declared in the engine env). Callers that may run without
it should import this module lazily and degrade gracefully.
"""

from __future__ import annotations

import difflib
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

# YAML keys named "model" clash with pydantic's protected "model_" namespace.
_BASE = ConfigDict(extra="forbid", protected_namespaces=())


# ---------------------------------------------------------------------------
# Shared sections
# ---------------------------------------------------------------------------

class AutoSplit(BaseModel):
    model_config = _BASE

    enabled: bool = False
    output_dir: str = "tmp_split"
    val_split: float = Field(0.1, ge=0, le=1)
    test_split: float = Field(0.0, ge=0, le=1)
    seed: int = 42
    # Only the segmentation splitter reads source_dir; tolerated elsewhere
    # because older templates carried it.
    source_dir: Optional[str] = None


# YOLO-style class map: {id: name} or plain ordered list.
Names = Union[Dict[Union[int, str], Union[str, int]], List[Union[str, int]]]


def _names_count(names) -> Optional[int]:
    if isinstance(names, dict):
        return len(names)
    if isinstance(names, (list, tuple)):
        return len(names)
    return None


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

class _ClsModel(BaseModel):
    model_config = _BASE

    num_classes: int = Field(ge=2)
    class_names: Optional[List[Union[str, int]]] = None
    input_shape: List[int]
    dropout: float = Field(0.0, ge=0, le=1)
    gaussian_noise: float = Field(0.0, ge=0)

    @field_validator("input_shape")
    @classmethod
    def _shape_hwc(cls, v):
        if len(v) != 3 or any(x <= 0 for x in v):
            raise ValueError("input_shape must be [H, W, C] with 3 positive values")
        return v


class _ClsTest(BaseModel):
    model_config = _BASE

    threshold: float = Field(0.5, ge=0, le=1)
    mode: Optional[str] = None


class _ClassWeights(BaseModel):
    model_config = _BASE

    enabled: bool = False


class ClassificationConfig(BaseModel):
    model_config = _BASE

    train_dir: str = "train"
    val_dir: str = "val"
    test_dir: Optional[str] = None
    test: _ClsTest = _ClsTest()
    batch_size: int = Field(gt=0)
    num_workers: int = Field(4, ge=0)
    use_pretrained_model: bool = False
    pretrained_model_path: Optional[str] = None
    checkpoint_filepath: Optional[str] = None  # legacy, kept in old configs
    model: _ClsModel
    class_weights: _ClassWeights = _ClassWeights()
    epochs: int = Field(gt=0)
    # Early stopping: epochs without an improved checkpoint before stopping
    # (0/None = train for all the epochs). Shared knob across every backend.
    patience: Optional[int] = Field(None, ge=0)
    lr: float = Field(gt=0)
    decay_after_n_epochs: Optional[float] = None  # legacy
    monitor_metric: Optional[str] = None          # legacy
    mode: Optional[str] = None                    # legacy
    show_augmentations: bool = False
    # Keras-style augmentation params: the trainer honours a documented subset
    # and ignores the rest by design, so the inner dicts stay free-form.
    augmentation: Optional[Dict[str, Optional[Dict[str, Any]]]] = None
    auto_split: AutoSplit = AutoSplit()


# ---------------------------------------------------------------------------
# Object detection (Ultralytics YOLO) — also used by yolo_segmentation
# ---------------------------------------------------------------------------

class ODConfig(BaseModel):
    model_config = _BASE

    train_dir: Optional[str] = None
    val_dir: Optional[str] = None
    test_dir: Optional[str] = None
    names: Optional[Names] = None
    nc: Optional[int] = Field(None, gt=0)
    model: Optional[str] = None
    weights: Optional[str] = None  # legacy alias for model
    img: Optional[int] = Field(None, gt=0)
    imgsz: Optional[Union[int, List[int]]] = None
    batch: int = Field(16, gt=0)
    epochs: int = Field(100, gt=0)
    patience: Optional[int] = Field(None, ge=0)
    run_name: Optional[str] = None
    # Forwarded to YOLO.train after filtering against the known Ultralytics
    # keys (legacy YOLOv5-only keys are dropped by the wrapper) — free-form.
    hyperparameters: Optional[Dict[str, Any]] = None
    # Declarative albumentations pipeline (see albumentations_builder). Only the
    # shape is checked here — that each entry is a mapping carrying a `name` —
    # because the transform names and their parameters are validated for real when
    # the pipeline is built, against the installed albumentations version.
    albumentations: Optional[List[Dict[str, Any]]] = None
    auto_split: AutoSplit = AutoSplit()

    @field_validator("albumentations")
    @classmethod
    def _entries_have_a_name(cls, v):
        for i, entry in enumerate(v or []):
            if "name" not in entry:
                raise ValueError(f"albumentations[{i}]: missing the 'name' key")
        return v

    @field_validator("nc")
    @classmethod
    def _nc_matches_names(cls, v, info):
        n = _names_count(info.data.get("names"))
        if v is not None and n is not None and v != n:
            raise ValueError(f"nc={v} but 'names' contains {n} classes")
        return v


# ---------------------------------------------------------------------------
# RF-DETR
# ---------------------------------------------------------------------------

_RFDETR_VARIANTS = {
    "rfdetr_nano", "nano", "rfdetr_small", "small",
    "rfdetr_medium", "medium", "rfdetr_large", "large",
    "rfdetr_seg_nano", "seg_nano", "rfdetr_seg_small", "seg_small",
    "rfdetr_seg_medium", "seg_medium", "rfdetr_seg_large", "seg_large",
}


class RFDETRConfig(BaseModel):
    model_config = _BASE

    train_dir: Optional[str] = None
    val_dir: Optional[str] = None
    test_dir: Optional[str] = None
    names: Optional[Names] = None
    nc: Optional[int] = Field(None, gt=0)
    model: str = "rfdetr_small"
    resolution: Optional[int] = Field(None, gt=0)
    epochs: int = Field(50, gt=0)
    batch_size: int = Field(4, gt=0)
    grad_accum_steps: int = Field(4, ge=1)
    lr: float = Field(1e-4, gt=0)
    early_stopping: bool = False
    # Epochs without improvement before stopping; setting it also enables
    # RF-DETR's early stopping (see the wrapper).
    patience: Optional[int] = Field(None, ge=0)
    run_name: Optional[str] = None
    auto_split: AutoSplit = AutoSplit()

    @field_validator("model")
    @classmethod
    def _known_variant(cls, v):
        if str(v).strip().lower() not in _RFDETR_VARIANTS:
            raise ValueError(
                f"unknown RF-DETR variant '{v}' - valid: "
                f"{', '.join(sorted(_RFDETR_VARIANTS))}"
            )
        return v

    # NOTE: no divisibility check on ``resolution`` here — the required divisor
    # is ``patch_size * num_windows``, which differs per variant (32 for the
    # detection variants, 12/24 for the segmentation ones). RF-DETR validates it
    # at train start with a clear, exact message, so we only require a positive
    # int and leave the block-size rule to the library (single source of truth).

    @field_validator("nc")
    @classmethod
    def _nc_matches_names(cls, v, info):
        n = _names_count(info.data.get("names"))
        if v is not None and n is not None and v != n:
            raise ValueError(f"nc={v} but 'names' contains {n} classes")
        return v


# ---------------------------------------------------------------------------
# Segmentation (PyTorch / SMP)
# ---------------------------------------------------------------------------

class _SegModel(BaseModel):
    model_config = _BASE

    input_size: List[int]
    architecture: str = "fpn"
    backbone: str = "resnet34"
    in_channels: int = Field(3, ge=1)
    out_classes: int = Field(1, ge=1)

    @field_validator("input_size")
    @classmethod
    def _size_div_32(cls, v):
        if len(v) != 2 or any(x <= 0 for x in v):
            raise ValueError("input_size must be [H, W] with 2 positive values")
        if any(x % 32 != 0 for x in v):
            raise ValueError(
                f"input_size={v}: H and W must be multiples of 32 "
                f"(the encoder has 5 downsampling stages)"
            )
        return v


class _SegTraining(BaseModel):
    model_config = _BASE

    epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    lr: float = Field(2e-4, gt=0)
    num_workers: int = Field(2, ge=0)
    # Early stopping on the metric the checkpoint monitors (0/None = off).
    patience: Optional[int] = Field(None, ge=0)


class _SegOutput(BaseModel):
    model_config = _BASE

    checkpoint_dir: Optional[str] = None  # legacy, path derived by the trainer
    checkpoint_name: Optional[str] = None
    monitor: str = "valid_loss"
    save_top_k: int = Field(1, ge=1)
    mode: Literal["min", "max"] = "min"


class _SplitRatios(BaseModel):
    model_config = _BASE

    train: float = Field(0.85, ge=0, le=1)
    val: float = Field(0.15, ge=0, le=1)
    test: float = Field(0.0, ge=0, le=1)

    @field_validator("test")
    @classmethod
    def _val_test_budget(cls, v, info):
        if info.data.get("val", 0) + v >= 1:
            raise ValueError("val + test must leave room for train (< 1)")
        return v


class SegmentationConfig(BaseModel):
    model_config = _BASE

    train_dir: Optional[str] = None
    val_dir: Optional[str] = None
    test_dir: Optional[str] = None
    model: _SegModel
    training: _SegTraining
    # Albumentations pipeline built dynamically from these entries.
    augmentation: Optional[List[Dict[str, Any]]] = None
    auto_split: AutoSplit = AutoSplit()
    split_ratios: _SplitRatios = _SplitRatios()
    output: _SegOutput = _SegOutput()
    show_augmentation_samples: bool = True

    @field_validator("augmentation")
    @classmethod
    def _each_has_name(cls, v):
        if v is not None:
            for i, entry in enumerate(v):
                if "name" not in entry:
                    raise ValueError(f"augmentation[{i}]: missing 'name' key")
        return v


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

SCHEMAS: Dict[str, type] = {
    "classification": ClassificationConfig,
    "object_detection": ODConfig,
    "yolo_segmentation": ODConfig,
    "object_detection_rfdetr": RFDETRConfig,
    "rfdetr_segmentation": RFDETRConfig,   # same config shape, seg variants
    "segmentation": SegmentationConfig,
    # anomaly_detection: owned/validated by anomalib (OmegaConf) — no schema.
}


def _known_keys(schema: type) -> set:
    """All field names in the schema tree (for typo suggestions)."""
    keys = set()
    stack = [schema]
    while stack:
        model = stack.pop()
        for name, field in model.model_fields.items():
            keys.add(name)
            annotation = field.annotation
            for candidate in getattr(annotation, "__args__", (annotation,)):
                if isinstance(candidate, type) and issubclass(candidate, BaseModel):
                    stack.append(candidate)
    return keys


def validate_config(model_type: str, config: dict) -> List[str]:
    """Validate a config dict against the schema of ``model_type``.

    Returns:
        A list of human-readable error strings (empty = valid). Types without
        a schema (e.g. ``anomaly_detection``) always validate.
    """
    schema = SCHEMAS.get(model_type)
    if schema is None:
        return []

    try:
        schema.model_validate(config or {})
        return []
    except ValidationError as exc:
        known = _known_keys(schema)
        errors = []
        for err in exc.errors():
            path = ".".join(str(p) for p in err["loc"]) or "<root>"
            if err["type"] == "extra_forbidden":
                unknown = str(err["loc"][-1])
                hint = difflib.get_close_matches(unknown, known, n=1)
                suggestion = f" - did you mean '{hint[0]}'?" if hint else ""
                errors.append(f"{path}: unknown key{suggestion}")
            else:
                errors.append(f"{path}: {err['msg']}")
        return errors
