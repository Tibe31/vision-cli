"""Shared HTTP serving harness (FastAPI) for the per-backend ``serve.py`` scripts.

Each backend builds a ``predict(image, conf) -> dict`` callable (reusing the
exact preprocessing/postprocessing of its ``test.py``) plus a small ``meta``
dict, and hands them here. This module owns the HTTP surface — one uniform
contract across every task:

* ``GET  /``        — service info (task, backend, engine, device, endpoints)
* ``GET  /health``  — liveness probe
* ``POST /predict`` — multipart image upload (optional ``?conf=``) -> JSON
* ``GET  /docs``    — interactive Swagger UI (provided by FastAPI)

FastAPI/uvicorn are imported lazily so importing this module (e.g. in tests that
only build the app) does not require uvicorn to be installed.
"""

import io
from collections.abc import Callable
from typing import Optional

# NOTE: no ``from __future__ import annotations`` here — FastAPI/pydantic resolve
# the endpoint parameter annotations (UploadFile, ...) at runtime, and stringised
# annotations break that ("class not fully defined").


def build_app(predict_fn: Callable, *, meta: dict):
    """Return a FastAPI app exposing the common endpoints around ``predict_fn``.

    ``predict_fn(image, conf)`` takes a PIL ``Image`` (RGB) and an optional
    confidence override, and returns a JSON-serialisable dict.
    """
    from fastapi import FastAPI, File, HTTPException, Query, UploadFile
    from PIL import Image

    app = FastAPI(title=meta.get("title", "Vision CLI — serve"))
    info = {"service": "vision-cli", **meta,
            "endpoints": ["/predict", "/health", "/docs"]}

    @app.get("/")
    def root() -> dict:
        return info

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", **meta}

    @app.post("/predict")
    async def predict(file: UploadFile = File(...), conf: Optional[float] = Query(None)):
        data = await file.read()
        try:
            image = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:  # noqa: BLE001 — any decode failure is a bad request
            raise HTTPException(
                status_code=400, detail="File immagine non valido o illeggibile.") from None
        return predict_fn(image, conf)

    return app


def serve(predict_fn: Callable, *, meta: dict, host: str = "127.0.0.1", port: int = 8000) -> None:
    """Build the app and run it with uvicorn (blocking; Ctrl+C to stop)."""
    import uvicorn

    app = build_app(predict_fn, meta=meta)
    title = meta.get("title", "serve")
    print(f"\n[serve] {title}")
    print(f"[serve] In ascolto su http://{host}:{port}   (Swagger UI: /docs)")
    print("[serve] Premi Ctrl+C per fermare il server.\n")
    # We expose no WebSocket endpoints. uvicorn still logs a warning for every
    # stray WebSocket upgrade request it receives (e.g. a browser tab left open
    # from another app on the same port), and — with no ws library installed —
    # a second "No supported WebSocket library" warning. ws="none" disables the
    # protocol; the log filter drops the two cosmetic warnings so they don't look
    # like errors. (Using a different --port avoids the stray client entirely.)
    import logging

    class _DropWsNoise(logging.Filter):
        _NOISE = ("Unsupported upgrade request", "No supported WebSocket library")

        def filter(self, record: logging.LogRecord) -> bool:
            return not any(n in record.getMessage() for n in self._NOISE)

    logging.getLogger("uvicorn.error").addFilter(_DropWsNoise())
    uvicorn.run(app, host=host, port=port, log_level="info", ws="none")
