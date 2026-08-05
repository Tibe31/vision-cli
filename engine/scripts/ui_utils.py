"""Pure rendering helpers for the Streamlit UI.

No Streamlit dependency: these take a PIL image plus a predictor's output dict and
return a rendered PIL image (boxes/polygons, mask overlay, anomaly heat-map). Kept
separate from ``ui_app.py`` so the drawing logic is unit-testable without a GUI.
"""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image, ImageDraw

# Distinct-ish colours cycled by class index.
_PALETTE = [
    (230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60),
    (250, 190, 190), (0, 128, 128), (170, 110, 40), (128, 0, 0),
]


def _color(index: int) -> tuple:
    return _PALETTE[int(index) % len(_PALETTE)]


def decode_png_b64(b64: str) -> Image.Image:
    """Decode a base64 PNG (as returned by the seg/anomaly predictors) to a PIL image."""
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def draw_detections(image: Image.Image, detections: list, box_width: int = 3) -> Image.Image:
    """Draw bounding boxes (and polygons, if present) with class+confidence labels."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    for det in detections:
        color = _color(det.get("class", 0))
        poly = det.get("polygon")
        if poly and len(poly) >= 3:
            draw.polygon([tuple(p) for p in poly], outline=color, width=2)
        x1, y1, x2, y2 = det["bbox_xyxy"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=box_width)
        label = f"{det.get('class_name', det.get('class', ''))} {det.get('confidence', 0):.2f}"
        draw.text((x1 + 2, max(0, y1 - 12)), label, fill=color)
    return img


def overlay_mask(image: Image.Image, mask: Image.Image,
                 color: tuple = (255, 0, 0), alpha: float = 0.45) -> Image.Image:
    """Blend a binary foreground mask (PIL, any size) over the image in one colour."""
    img = image.convert("RGB")
    mask_np = np.asarray(mask.convert("L").resize(img.size)) > 127
    base = np.asarray(img).astype("float32")
    tint = np.array(color, dtype="float32")
    base[mask_np] = base[mask_np] * (1.0 - alpha) + tint * alpha
    return Image.fromarray(base.clip(0, 255).astype("uint8"))


def overlay_heatmap(image: Image.Image, heatmap: Image.Image, alpha: float = 0.5) -> Image.Image:
    """Blend an (already colour-mapped) heat-map over the image."""
    img = image.convert("RGB")
    heat = np.asarray(heatmap.convert("RGB").resize(img.size)).astype("float32")
    base = np.asarray(img).astype("float32")
    blended = base * (1.0 - alpha) + heat * alpha
    return Image.fromarray(blended.clip(0, 255).astype("uint8"))
