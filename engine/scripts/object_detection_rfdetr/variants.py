"""Model names shared by the CLI and the RF-DETR task environment."""

DETECTION_VARIANTS = {
    "atto": "RFDETRAtto",
    "femto": "RFDETRFemto",
    "pico": "RFDETRPico",
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
}
SEGMENTATION_VARIANTS = {
    "nano": "RFDETRSegNano",
    "small": "RFDETRSegSmall",
    "medium": "RFDETRSegMedium",
    "large": "RFDETRSegLarge",
}
VARIANT_ALIASES = {}
for variants, prefix in ((DETECTION_VARIANTS, ""), (SEGMENTATION_VARIANTS, "seg_")):
    for size, class_name in variants.items():
        VARIANT_ALIASES[f"{prefix}{size}"] = class_name
        VARIANT_ALIASES[f"rfdetr_{prefix}{size}"] = class_name

COMPACT_ONNX_SUFFIX = "_rfdetr_cpu.onnx"
