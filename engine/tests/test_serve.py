import io
import sys
from pathlib import Path

from PIL import Image

SCRIPTS_PATH = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH))

import serve_utils


def _client():
    from fastapi.testclient import TestClient

    def predict(image, conf):
        return {"w": image.width, "h": image.height, "conf": conf, "mode": image.mode}

    app = serve_utils.build_app(predict, meta={
        "title": "t", "task": "detection", "backend": "b", "engine": "ONNX", "device": "cpu"})
    return TestClient(app)


def _png_bytes(size=(12, 10)):
    buf = io.BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_info_expose_meta():
    client = _client()
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["backend"] == "b" and h["engine"] == "ONNX"
    root = client.get("/").json()
    assert "/predict" in root["endpoints"] and root["task"] == "detection"


def test_predict_decodes_image_and_calls_predictor():
    client = _client()
    r = client.post("/predict", files={"file": ("a.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["w"] == 12 and body["h"] == 10 and body["mode"] == "RGB"
    assert body["conf"] is None  # no override -> None passed through


def test_predict_forwards_conf_query():
    client = _client()
    r = client.post("/predict?conf=0.4", files={"file": ("a.png", _png_bytes(), "image/png")})
    assert r.status_code == 200 and r.json()["conf"] == 0.4


def test_predict_rejects_non_image():
    client = _client()
    r = client.post("/predict", files={"file": ("x.txt", b"not-an-image", "text/plain")})
    assert r.status_code == 400
