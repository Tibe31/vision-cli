"""Convert a trained standard ONNX model while preserving its input/output types."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel


class TensorCalibrationReader(CalibrationDataReader):
    def __init__(self, value, samples):
        self.name = value.name
        self.samples = samples
        tensor = value.type.tensor_type
        dims = tensor.shape.dim
        if not dims or len(dims) != self.samples.ndim or self.samples.shape[0] == 0:
            raise ValueError("Calibration requires a non-empty array with the ONNX input rank.")
        if dims[0].dim_value > 1:
            raise ValueError("Calibration supports batch-one or dynamic-batch ONNX inputs.")
        for axis, dim in enumerate(dims[1:], start=1):
            if dim.dim_value and dim.dim_value != self.samples.shape[axis]:
                raise ValueError(f"Calibration input axis {axis} must have size {dim.dim_value}.")
        expected = onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type)
        if self.samples.dtype != expected or not np.isfinite(self.samples).all():
            raise ValueError(f"Calibration tensors must be finite and have dtype {expected}.")
        self.index = 0

    def get_next(self):
        if self.index == len(self.samples):
            return None
        index = self.index
        self.index += 1
        return {self.name: np.ascontiguousarray(self.samples[index:index + 1])}

    def rewind(self):
        self.index = 0


def _image_samples(directory, backend, source, shape):
    from PIL import Image

    if len(shape) != 4 or shape[1] != 3 or min(shape[2:]) <= 0:
        raise ValueError("Image calibration needs a fixed RGB spatial shape. Use --calibration-npz.")
    height, width = shape[2:]
    if backend == "classification":
        from classification.preprocessing import preprocess_image

        def transform(image):
            return preprocess_image(image[:, :, ::-1], height, width).transpose(2, 0, 1)
    elif backend == "segmentation":
        from segmentation.test import input_transform

        preprocess = input_transform((height, width))

        def transform(image):
            return preprocess(image).numpy()
    elif backend in {"object_detection_rfdetr", "rfdetr_segmentation"}:
        from object_detection_rfdetr.test import _rfdetr_preprocess

        def transform(image):
            return _rfdetr_preprocess(image, (height, width))[0][0]
    elif backend in {"object_detection", "yolo_segmentation"}:
        from ultralytics.data.augment import LetterBox

        letterbox = LetterBox(new_shape=(height, width), auto=False)

        def transform(image):
            return letterbox(image=image).transpose(2, 0, 1).astype(np.float32) / 255
    elif backend == "anomaly_detection":
        import albumentations as A

        metadata = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
        preprocess = A.from_dict(metadata["transform"])

        def transform(image):
            return np.asarray(preprocess(image=image)["image"], dtype=np.float32)
    else:
        raise ValueError(f"Unsupported image calibration backend: {backend}")

    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    files = sorted(path for path in directory.rglob("*")
                   if path.is_file() and path.suffix.lower() in extensions)
    if not files:
        raise ValueError(f"No calibration images found in {directory}.")
    selected = np.linspace(0, len(files) - 1, num=min(64, len(files)), dtype=int)
    samples = []
    for index in selected:
        with Image.open(files[index]) as image:
            samples.append(transform(np.asarray(image.convert("RGB"))))
    return np.stack(samples)


def _calibration_reader(model, source, calibration, images, backend):
    initializers = {tensor.name for tensor in model.graph.initializer}
    inputs = [value for value in model.graph.input if value.name not in initializers]
    if len(inputs) != 1:
        raise ValueError("Calibration supports a single ONNX input.")
    value = inputs[0]
    if calibration:
        with np.load(calibration, allow_pickle=False) as archive:
            samples = archive[value.name] if value.name in archive else archive["images"]
    elif images:
        shape = [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        samples = _image_samples(images, backend, source, shape)
    else:
        raise ValueError("INT8 requires calibration images or preprocessed tensors.")
    return TensorCalibrationReader(value, samples)


def _check_rfdetr_int8_detections(source, candidate, samples):
    """Reject RF-DETR exports that lose detections on their calibration inputs."""
    import onnxruntime as ort
    import torch
    from rfdetr.models.postprocess import PostProcess

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    sessions = [ort.InferenceSession(str(path), sess_options=options,
                                     providers=["CPUExecutionProvider"])
                for path in (source, candidate)]
    postprocess = PostProcess(num_select=300)
    counts = [0, 0]
    for sample in samples[:min(3, len(samples))]:
        batch = np.ascontiguousarray(sample[None])
        for index, session in enumerate(sessions):
            outputs = dict(zip((port.name for port in session.get_outputs()),
                               session.run(None, {session.get_inputs()[0].name: batch})))
            result = postprocess(
                {"pred_boxes": torch.from_numpy(outputs["dets"]),
                 "pred_logits": torch.from_numpy(outputs["labels"])},
                target_sizes=torch.ones((1, 2)),
            )[0]
            counts[index] += int((result["scores"] > 0.25).sum())
    print(f"[INFO] RF-DETR INT8 calibration check: FP32 {counts[0]} detections, "
          f"INT8 {counts[1]} detections (up to 3 images, confidence > 0.25).")
    if counts[0] < 3:
        print("[WARN] The FP32 model detected too few objects to check INT8 quality reliably; "
              "include calibration images with visible target objects.")
    if counts[0] >= 3 and counts[1] < max(1, counts[0] // 4):
        raise ValueError(
            "RF-DETR INT8 validation failed: the FP32 model found "
            f"{counts[0]} detections on calibration samples, but INT8 found {counts[1]}. "
            "The INT8 file was not saved. Try more diverse calibration images; "
            "if the check still fails, use FP16. Calibration images do not need labels."
        )


def convert(source: Path, output: Path, precision: str, calibration=None, images=None, backend=None):
    if source.resolve() == output.resolve():
        raise ValueError("The converted ONNX must have its own path.")
    model = onnx.load(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        candidate = Path(scratch) / output.name
        if precision == "fp16":
            graph = convert_float_to_float16(model, keep_io_types=True)
            OnnxModel(graph).topological_sort()
            onnx.save(graph, candidate)
        else:
            reader = _calibration_reader(model, source, calibration, images, backend)
            opset = next((entry.version for entry in model.opset_import if entry.domain in ("", "ai.onnx")), 0)
            quantize_static(
                str(source), str(candidate), reader,
                quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
                weight_type=QuantType.QInt8, per_channel=opset >= 13,
            )
            graph = onnx.load(candidate)
            if not any(node.op_type == "QuantizeLinear" for node in graph.graph.node):
                raise ValueError("The graph has no operators quantized by ONNX Runtime.")
        onnx.checker.check_model(str(candidate))
        if precision == "int8" and backend == "object_detection_rfdetr":
            _check_rfdetr_int8_detections(source, candidate, reader.samples)
        os.replace(candidate, output)
    metadata = source.with_suffix(".json")
    if metadata.is_file():
        shutil.copy2(metadata, output.with_suffix(".json"))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("precision", choices=("fp16", "int8"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--calibration-npz", type=Path)
    group.add_argument("--calibration-images", type=Path)
    parser.add_argument("--backend")
    args = parser.parse_args()
    output = convert(args.source, args.output, args.precision, args.calibration_npz,
                     args.calibration_images, args.backend)
    print(f"ONNX {args.precision.upper()} saved to: {output} ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
