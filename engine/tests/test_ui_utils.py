import base64
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPTS_PATH = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH))

import ui_utils


def _img(w=40, h=30, color=(10, 20, 30)):
    return Image.new("RGB", (w, h), color)


def _png_b64(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_decode_png_b64_roundtrip():
    src = _img(16, 12, (1, 2, 3))
    out = ui_utils.decode_png_b64(_png_b64(src))
    assert out.size == (16, 12)


def test_draw_detections_keeps_size_and_draws():
    img = _img()
    dets = [
        {"class": 0, "class_name": "a", "confidence": 0.9, "bbox_xyxy": [2, 2, 20, 18]},
        {"class": 1, "class_name": "b", "confidence": 0.5, "bbox_xyxy": [5, 5, 30, 25],
         "polygon": [[5, 5], [30, 5], [30, 25], [5, 25]]},
    ]
    out = ui_utils.draw_detections(img, dets)
    assert out.size == img.size and out.mode == "RGB"
    # Something was drawn (the flat background changed).
    assert np.asarray(out).sum() != np.asarray(img).sum()


def test_draw_detections_empty_is_noop_sized():
    img = _img()
    out = ui_utils.draw_detections(img, [])
    assert out.size == img.size


def test_overlay_mask_tints_only_foreground():
    img = _img(20, 20, (0, 0, 0))
    mask = Image.new("L", (20, 20), 0)
    for y in range(0, 10):
        for x in range(0, 10):
            mask.putpixel((x, y), 255)
    out = np.asarray(ui_utils.overlay_mask(img, mask, color=(255, 0, 0), alpha=0.5))
    assert out.shape == (20, 20, 3)
    assert out[0, 0, 0] > 0      # foreground tinted red
    assert out[19, 19, 0] == 0   # background untouched


def test_overlay_heatmap_keeps_size():
    img = _img(24, 24)
    heat = Image.new("RGB", (12, 12), (255, 0, 0))  # smaller -> resized internally
    out = ui_utils.overlay_heatmap(img, heat)
    assert out.size == (24, 24)
