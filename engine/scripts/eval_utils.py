"""Shared helpers for the per-task ``evaluate`` scripts.

Every evaluate flow produces the same deliverable: a printed metrics table and
a ``metrics.json`` report under ``artifacts/<commessa>/<modello>/metrics/``.
The evaluate scripts are deliberately **non-interactive**: when no
``--model-path`` is given they pick the newest matching checkpoint, so the
flow is deterministic and scriptable (menu users get the latest model, which
is what they want in practice).
"""

from __future__ import annotations

import datetime
import glob
import json
import os
from collections.abc import Sequence
from pathlib import Path


def newest_file(root, patterns: Sequence[str]) -> str | None:
    """Return the most recently modified file under ``root`` matching any pattern.

    Args:
        root: Directory to search (recursively).
        patterns: Glob patterns relative to ``root`` (e.g. ``["**/*.pt"]``).
    """
    candidates: list = []
    for pattern in patterns:
        candidates.extend(glob.glob(os.path.join(str(root), pattern), recursive=True))
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def resolve_split_dir(candidates: Sequence) -> Path | None:
    """Return the first existing directory among ``candidates`` (or None)."""
    for cand in candidates:
        cand = Path(cand)
        if cand.is_dir():
            return cand
    return None


def save_report(task: str, commessa: str, modello: str, model_file: str,
                split_dir: str, num_images: int, metrics: dict,
                artifacts_root) -> str:
    """Write ``metrics.json`` under the model's artifacts and print a table.

    Returns the path of the written report.
    """
    report = {
        "task": task,
        "commessa": commessa,
        "modello": modello,
        "model_file": str(model_file),
        "split_dir": str(split_dir),
        "num_images": num_images,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "metrics": metrics,
    }
    out_dir = Path(artifacts_root) / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    width = max((len(k) for k in metrics), default=10)
    print("\n" + "=" * (width + 14))
    print(f" METRICHE — {task} ({num_images} immagini)")
    print("=" * (width + 14))
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f" {key:<{width}} : {value:.4f}")
        elif not isinstance(value, (dict, list)):
            print(f" {key:<{width}} : {value}")
    print("=" * (width + 14))
    print(f" Report completo: {out_path}")
    return str(out_path)
