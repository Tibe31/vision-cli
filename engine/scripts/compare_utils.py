"""Pure helpers for the ``compare`` command (unit-testable, no side effects).

``compare`` is a decision tool: "for my dataset, is RF-DETR or Ultralytics YOLO
the better object detector?". It trains several backends on the *same* labelled
dataset and reports the metrics that actually drive the choice — accuracy
(mAP), inference latency (ms/image) and model size (MB) — plus a plain-language
verdict on the trade-off.

Only backends that share a dataset format are comparable: object detection
(YOLO box labels: ``object_detection`` vs ``object_detection_rfdetr``) and
YOLO-format instance segmentation (polygon labels: ``yolo_segmentation`` vs
``rfdetr_segmentation``). Classification / semantic segmentation / anomaly use
different data and are out of scope.

This module holds the side-effect-free pieces: mapping a ``model`` string to its
model type, generating a per-backend ``config.yaml`` from the task template with
the shared parameters injected, and rendering the comparison table + verdict.
The orchestration (sequential train/evaluate) lives in ``cli.cmd_compare``.
"""

from __future__ import annotations

from pathlib import Path

import yaml


def model_type_for_backend(model_string: str) -> str:
    """Map a ``model`` string (e.g. ``yolo11n``, ``rfdetr_seg_nano``) to its type.

    - contains ``rfdetr`` -> RF-DETR backend; ``+seg`` -> segmentation
    - otherwise Ultralytics YOLO; ``-seg`` / ``seg`` -> segmentation
    """
    s = str(model_string).strip().lower()
    is_seg = "seg" in s
    if "rfdetr" in s:
        return "rfdetr_segmentation" if is_seg else "object_detection_rfdetr"
    return "yolo_segmentation" if is_seg else "object_detection"


# Ultralytics ships instance segmentation weights only for YOLOv8 and YOLO11 —
# there is no yolov5/yolov9/yolov10 ``-seg``. Catch that class of typo up front
# (a bare ``YOLO("yolov5n-seg")`` fails deep inside training with a cryptic
# FileNotFoundError only after the run has already started).
YOLO_SEG_FAMILIES = ("yolov8", "yolo11")


def invalid_backend_reason(model_string: str) -> str | None:
    """Return a human-readable reason if a backend string is unusable, else None.

    Currently guards the one stable, high-confidence case: an Ultralytics YOLO
    *segmentation* model outside the v8/v11 families (v5/v9/v10 have no ``-seg``
    weights). RF-DETR variants are validated by their own schema and left alone.
    """
    s = str(model_string).strip().lower()
    if "rfdetr" in s:
        return None
    if "seg" in s and not s.startswith(YOLO_SEG_FAMILIES):
        family = s.split("-")[0] or s
        return (f"'{model_string}': YOLO segmentation exists only for v8 and v11 "
                f"(e.g. yolov8n-seg, yolo11n-seg) - not for '{family}'.")
    return None


def is_comparable_set(backends: list[str]) -> tuple[bool, str]:
    """Return (ok, task) if all backends belong to the same comparable family.

    The two families are detection (box labels) and YOLO-format segmentation
    (polygon labels); mixing them (or an empty list) is rejected.
    """
    if not backends:
        return False, ""
    tasks = {"segmentation" if "seg" in model_type_for_backend(b) else "detection"
             for b in backends}
    if len(tasks) != 1:
        return False, ""
    return True, next(iter(tasks))


def build_backend_config(model_type: str, model_string: str, base_config: dict,
                         run_name: str, templates_dir, epochs: int | None = None,
                         seed: int = 42) -> dict:
    """Generate a config.yaml dict for one backend from its task template.

    Starts from ``templates_dir/<model_type>/config.yaml`` (already in that
    backend's native format) and injects the parameters that must match across
    the comparison for it to be fair: the dataset's ``names``/``nc``, a shared
    ``epochs`` and ``auto_split.seed`` (identical seed -> identical train/val
    split), plus a per-backend ``run_name`` so artifacts don't collide.
    """
    template_path = Path(templates_dir) / model_type / "config.yaml"
    text = template_path.read_text(encoding="utf-8")
    # Templates carry __placeholders__; neutralise them (source_dir is ignored by
    # the OD/RF-DETR splitters, which read dataset/images directly).
    text = text.replace("__modello__", "").replace("__commessa__", "")
    cfg = yaml.safe_load(text) or {}

    cfg["model"] = model_string
    cfg["run_name"] = run_name
    names = base_config.get("names")
    if names is not None:
        cfg["names"] = names
        cfg["nc"] = len(names)
    if epochs is not None:
        cfg["epochs"] = int(epochs)

    auto = cfg.get("auto_split") or {}
    auto["enabled"] = True
    auto["seed"] = int(seed)
    cfg["auto_split"] = auto
    return cfg


def _fmt(value, spec: str = "") -> str:
    return "—" if value is None else (f"{value:{spec}}" if spec else str(value))


def render_table(task: str, project: str, model: str, results: list[dict]) -> str:
    """Render the comparison as a monospace table (returned as a string)."""
    headers = ["Backend", "mAP50", "mAP50-95", "Pre (ms/img)", "Infer (ms/img)", "Post (ms/img)", "size (MB)"]
    rows = [[
        r["backend"],
        _fmt(r.get("mAP50"), ".3f"),
        _fmt(r.get("mAP50_95"), ".3f"),
        _fmt(r.get("preprocessing_ms_per_image"), ".1f"),
        _fmt(r.get("ms_per_image"), ".1f"),
        _fmt(r.get("postprocessing_ms_per_image"), ".1f"),
        _fmt(r.get("size_mb"), ".1f"),
    ] for r in results]
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]

    def line(cells):
        return "  ".join(c.ljust(widths[i]) for i, c in enumerate(cells))

    sep = "=" * (sum(widths) + 2 * (len(widths) - 1))
    out = [sep, f" COMPARISON - {project}/{model} ({task})", sep,
           line(headers), "-" * len(sep)]
    out += [line(row) for row in rows]
    out.append(sep)
    return "\n".join(out)


def verdict(results: list[dict]) -> str:
    """Produce a plain-language trade-off verdict from the collected metrics."""
    scored = [r for r in results if r.get("mAP50_95") is not None]
    if len(scored) < 2:
        return ("Incomplete comparison: at least two backends with valid metrics "
                "are needed for a verdict.")

    best_acc = max(scored, key=lambda r: r["mAP50_95"])
    timed = [r for r in scored if r.get("ms_per_image")]
    sized = [r for r in scored if r.get("size_mb")]
    fastest = min(timed, key=lambda r: r["ms_per_image"]) if timed else None
    smallest = min(sized, key=lambda r: r["size_mb"]) if sized else None

    lines = [f"Most accurate:  {best_acc['backend']} (mAP50-95 {best_acc['mAP50_95']:.3f})"]
    if fastest:
        lines.append(f"Fastest:        {fastest['backend']} ({fastest['ms_per_image']:.1f} ms/img)")
    if smallest:
        lines.append(f"Smallest:       {smallest['backend']} ({smallest['size_mb']:.1f} MB)")

    # Two-backend trade-off sentence (the common case).
    if len(scored) == 2 and fastest and smallest:
        a, b = sorted(scored, key=lambda r: r["mAP50_95"], reverse=True)  # a = more accurate
        d_acc = (a["mAP50_95"] - b["mAP50_95"]) * 100
        if a["backend"] == best_acc["backend"] and a is not fastest:
            speed_ratio = a["ms_per_image"] / b["ms_per_image"] if b.get("ms_per_image") else None
            size_ratio = a["size_mb"] / b["size_mb"] if b.get("size_mb") else None
            trade = []
            if speed_ratio:
                trade.append(f"{speed_ratio:.1f}x slower")
            if size_ratio:
                trade.append(f"{size_ratio:.1f}x larger")
            tail = (" but " + " and ".join(trade)) if trade else ""
            lines.append("")
            lines.append(f"-> {a['backend']}: +{d_acc:.1f} mAP points{tail} than {b['backend']}.")
            lines.append(f"   Choose {a['backend']} if accuracy matters; "
                         f"{b['backend']} for latency/size (edge, real-time).")

    lines.append("")
    lines.append("NB: valid on THIS dataset, with these hyperparameters and epoch count. "
                 "With more epochs or different tuning the picture may change.")
    return "\n".join(lines)
