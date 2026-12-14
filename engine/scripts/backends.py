"""Task backend registry — orchestration metadata for each model type.

Because every task runs in its own uv environment (incompatible dependency
trees), the CLI cannot import task code in-process; it launches each task's
scripts as subprocesses in the right environment. This module centralises, per
model type, everything the orchestration layer needs to do that — the uv
environment, the train/test scripts, and a few per-type UI quirks — so the
knowledge is declared in one place instead of being scattered across
``config_paths`` and ``cli.py``. Adding a task = adding one entry to REGISTRY.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from config_paths import PATHS

SCRIPTS = Path(PATHS["scripts"])


@dataclass(frozen=True)
class Backend:
    """Orchestration metadata for one model type.

    Attributes:
        name: The model type (key used in ml_pipeline.yaml).
        env: The uv environment (under ``engine/envs/``) the task runs in.
        train: Train script path, relative to ``scripts/``.
        test: Test/inference script path, relative to ``scripts/``.
        test_conf_flag: CLI flag the test script expects for the confidence/
            threshold value (``--conf-thres`` for YOLO, ``--threshold`` otherwise).
        needs_test_folder: Whether the test flow should populate the
            ``test_folder`` from a previous validation split when it is missing.
        supports_input_size: Whether the test script accepts an ``--input-size``
            override for checkpoint inference.
        supports_device: Whether the test script accepts ``--device``.
        calib_normalization: How this model type normalises its input, so the
            OpenVINO INT8 quantization calibrates on data preprocessed the same
            way the model is actually fed. ``"imagenet"`` = ``[0,1]`` then ImageNet
            mean/std (segmentation, RF-DETR); ``"zero_one"`` = ``[0,1]`` only, no
            mean/std (classification, Ultralytics YOLO).
        evaluate: Quantitative-evaluation script path, relative to ``scripts/``
            (``None`` = the task has no evaluate flow, e.g. anomaly detection
            where anomalib's own test stage reports AUROC/F1).
        export: Standalone ONNX-export script path, relative to ``scripts/``,
            invoked as ``python <export> <commessa> <modello> <checkpoint>``
            (``None`` = the task has no dedicated ONNX export, e.g. anomaly
            detection where anomalib writes the ONNX during its test stage).
        predictor: Path (relative to ``scripts/``) of the backend's ``predictor.py``,
            which exposes ``build_predictor(commessa, modello, model_file, device)
            -> (predict, meta)``. Loaded by the Streamlit UI (``vision ui``).
            (``None`` = no interactive UI for this task.)
    """

    name: str
    env: str
    train: str
    test: str
    test_conf_flag: str = "--threshold"
    needs_test_folder: bool = True
    supports_input_size: bool = False
    supports_device: bool = False
    calib_normalization: str = "imagenet"
    evaluate: str | None = None
    export: str | None = None
    predictor: str | None = None

    @property
    def train_path(self) -> Path:
        return SCRIPTS / self.train

    @property
    def test_path(self) -> Path:
        return SCRIPTS / self.test

    @property
    def evaluate_path(self) -> Path | None:
        return SCRIPTS / self.evaluate if self.evaluate else None

    @property
    def export_path(self) -> Path | None:
        return SCRIPTS / self.export if self.export else None

    @property
    def predictor_path(self) -> Path | None:
        return SCRIPTS / self.predictor if self.predictor else None


REGISTRY: dict[str, Backend] = {
    "classification": Backend(
        "classification", "classification",
        "classification/train.py", "classification/test.py",
        supports_device=True,
        calib_normalization="zero_one",
        evaluate="classification/evaluate.py",
        export="classification/export.py",
        predictor="classification/predictor.py",
    ),
    "object_detection": Backend(
        "object_detection", "object_detection",
        "object_detection/train.py", "object_detection/test.py",
        test_conf_flag="--conf-thres",
        supports_input_size=True, supports_device=True,
        calib_normalization="zero_one",
        evaluate="object_detection/evaluate.py",
        export="object_detection/export.py",
        predictor="object_detection/predictor.py",
    ),
    # RF-DETR (Roboflow) — alternative object-detection backend to Ultralytics.
    # Own uv env (rfdetr's dependency tree conflicts with ultralytics' pins).
    # Uses ImageNet normalization (DETR/DINOv2 convention).
    "object_detection_rfdetr": Backend(
        "object_detection_rfdetr", "object_detection_rfdetr",
        "object_detection_rfdetr/train.py", "object_detection_rfdetr/test.py",
        test_conf_flag="--conf-thres",
        supports_device=True,
        calib_normalization="imagenet",
        evaluate="object_detection_rfdetr/evaluate.py",
        export="object_detection_rfdetr/export.py",
        predictor="object_detection_rfdetr/predictor.py",
    ),
    # RF-DETR instance segmentation — shares the same env and scripts; the scripts
    # switch to the RFDETRSeg* variants and mask I/O based on the config `model`
    # field (rfdetr_seg_nano/small/medium/large). Labels are YOLO-seg polygons.
    # Note: serving uses the .pth checkpoint (the exported ONNX/IR have no masks).
    "rfdetr_segmentation": Backend(
        "rfdetr_segmentation", "object_detection_rfdetr",
        "object_detection_rfdetr/train.py", "object_detection_rfdetr/test.py",
        test_conf_flag="--conf-thres",
        supports_device=True,
        calib_normalization="imagenet",
        evaluate="object_detection_rfdetr/evaluate.py",
        export="object_detection_rfdetr/export.py",
        predictor="object_detection_rfdetr/predictor.py",
    ),
    # Ultralytics YOLO segmentation — shares the object_detection wrappers/env.
    # Version-neutral: pick any -seg model in config.yaml (yolo11s-seg, yolov8s-seg,
    # ...). Distinct from the PyTorch "segmentation" task below.
    "yolo_segmentation": Backend(
        "yolo_segmentation", "object_detection",
        "object_detection/train.py", "object_detection/test.py",
        test_conf_flag="--conf-thres",
        supports_input_size=True, supports_device=True,
        calib_normalization="zero_one",
        evaluate="object_detection/evaluate.py",
        export="object_detection/export.py",
        predictor="object_detection/predictor.py",
    ),
    "segmentation": Backend(
        "segmentation", "segmentation",
        "segmentation/train.py", "segmentation/test.py",
        supports_input_size=True,
        supports_device=True,
        calib_normalization="imagenet",
        evaluate="segmentation/evaluate.py",
        export="segmentation/export.py",
        predictor="segmentation/predictor.py",
    ),
    "anomaly_detection": Backend(
        "anomaly_detection", "anomaly_detection",
        "anomaly_detection/train.py", "anomaly_detection/test.py",
        needs_test_folder=False,
        predictor="anomaly_detection/predictor.py",
    ),
}


def get_backend(model_type: str) -> Backend | None:
    """Return the Backend for a model type, or None if unknown."""
    return REGISTRY.get(model_type)


def env_for(model_type: str, model_env: str | None = None) -> str:
    """Resolve the uv environment for a model type.

    An explicit ``env`` from ml_pipeline.yaml wins; otherwise the registry's
    default is used. The ``yolo_segmentation`` alias always maps to the
    ``object_detection`` environment.
    """
    env = model_env or (REGISTRY[model_type].env if model_type in REGISTRY else model_type)
    return "object_detection" if env == "yolo_segmentation" else env
