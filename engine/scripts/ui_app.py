"""Streamlit UI for Vision CLI — upload an image, run the model, view the result.

Launched by ``vision ui`` (menu 16) via ``streamlit run`` in the chosen backend's
uv env. The backend's ``predictor.py`` is loaded dynamically and provides a
``predict(image, conf) -> dict``; this file only handles upload + visual output
(boxes, masks, heat-maps, class/probabilities) based on the task.

Args (after ``--``): ``--predictor <path> --commessa <c> --modello <m>
--model-file <f> [--device cpu|cuda]``.
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import streamlit as st
import ui_utils
from PIL import Image

_EXTS = ["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"]


def _parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictor", required=True)
    # Trained-project args (omitted in --demo mode).
    ap.add_argument("--commessa", default=None)
    ap.add_argument("--modello", default=None)
    ap.add_argument("--model-file", dest="model_file", default=None)
    # COCO-pretrained demo mode.
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--task", default="detection")
    ap.add_argument("--device", default=None)
    args, _ = ap.parse_known_args()
    return args


def _resolve_device(device):
    if device:
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def _load_predictor_module(path):
    p = Path(path)
    # The predictor imports its sibling `test` and shared scripts modules, so make
    # both its own dir and scripts/ importable before executing it.
    for d in (str(p.parent), str(p.parent.parent)):
        if d not in sys.path:
            sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location("backend_predictor", str(p))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@st.cache_resource(show_spinner="Carico il modello…")
def _get_predictor(predictor_path, commessa, modello, model_file, device):
    module = _load_predictor_module(predictor_path)
    return module.build_predictor(commessa, modello, model_file, device)


@st.cache_resource(show_spinner="Carico il modello COCO…")
def _get_demo_predictor(predictor_path, variant, task, device):
    module = _load_predictor_module(predictor_path)
    return module.build_demo_predictor(variant, task, device)


def _render(image, result, meta):
    task = result.get("task") or meta.get("task")
    if task in ("detection", "instance_segmentation"):
        st.image(ui_utils.draw_detections(image, result.get("detections", [])),
                 caption="Output", use_container_width=True)
        st.write(f"Oggetti rilevati: **{result.get('count', 0)}**")
        rows = [{"classe": d.get("class_name"), "confidence": round(d.get("confidence", 0), 3)}
                for d in result.get("detections", [])]
        if rows:
            st.dataframe(rows, use_container_width=True)
    elif task == "segmentation":
        mask = ui_utils.decode_png_b64(result["mask_png_base64"])
        c1, c2 = st.columns(2)
        c1.image(ui_utils.overlay_mask(image, mask), caption="Overlay", use_container_width=True)
        c2.image(mask, caption="Maschera", use_container_width=True)
        st.write(f"Copertura foreground: **{result.get('positive_ratio', 0) * 100:.2f}%**")
    elif task == "anomaly":
        c1, c2 = st.columns(2)
        c1.metric("Esito", "ANOMALO" if result.get("is_anomaly") else "normale")
        c2.metric("Score", f"{result.get('pred_score', 0):.3f}")
        if result.get("heatmap_png_base64"):
            heat = ui_utils.decode_png_b64(result["heatmap_png_base64"])
            st.image(ui_utils.overlay_heatmap(image, heat),
                     caption="Mappa di anomalia", use_container_width=True)
    elif task == "classification":
        c1, c2 = st.columns(2)
        c1.metric("Classe", str(result.get("class_name")))
        c2.metric("Score", f"{result.get('score', 0):.3f}")
        if result.get("probabilities"):
            st.bar_chart(result["probabilities"])
    else:
        st.json(result)


def main():
    st.set_page_config(page_title="Vision CLI", layout="wide")
    args = _parse_args()
    device = _resolve_device(args.device)
    if args.demo:
        predict, meta = _get_demo_predictor(args.predictor, args.variant, args.task, device)
    else:
        predict, meta = _get_predictor(args.predictor, args.commessa, args.modello,
                                       args.model_file, device)

    st.title(meta.get("title", "Vision CLI"))
    st.caption(f"task: {meta.get('task')} · engine: {meta.get('engine')} · device: {meta.get('device')}")
    conf = st.slider("Confidence / soglia", 0.0, 1.0, 0.5, 0.01)
    uploaded = st.file_uploader("Carica un'immagine", type=_EXTS)
    if uploaded is None:
        st.info("Carica un'immagine per eseguire l'inferenza.")
        return

    image = Image.open(uploaded).convert("RGB")
    col_in, col_out = st.columns(2)
    col_in.image(image, caption="Input", use_container_width=True)
    with st.spinner("Inferenza in corso…"):
        t0 = time.perf_counter()
        result = predict(image, conf)
        elapsed_ms = (time.perf_counter() - t0) * 1000
    with col_out:
        _render(image, result, meta)
        st.caption(f"⏱️ Inferenza: {elapsed_ms:.0f} ms (end-to-end; la 1ª immagine include il warm-up)")
    with st.expander("Output JSON"):
        st.json({k: v for k, v in result.items() if not str(k).endswith("_base64")})


main()
