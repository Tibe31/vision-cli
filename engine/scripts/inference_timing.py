"""Per-image inference timing with a separately reported first pass."""

import json
from pathlib import Path
from time import perf_counter

STAGES = ("preprocessing", "inference", "postprocessing")


def synchronized_time(device=None):
    if device is not None and str(device).startswith("cuda"):
        import torch

        torch.cuda.synchronize(device)
    return perf_counter()


class InferenceTimings:
    def __init__(self):
        self.warmup = None
        self.sample_count = 0
        self.totals = dict.fromkeys(STAGES, 0.0)

    def add(self, preprocessing, inference, postprocessing, *, images=1):
        times = dict(zip(STAGES, (preprocessing, inference, postprocessing)))
        if self.warmup is None:
            self.warmup = {"images": images, "milliseconds": times}
            return
        self.sample_count += images
        for stage, value in times.items():
            self.totals[stage] += value

    def add_boundaries(self, start, forward, decode, end, *, images=1):
        self.add((forward - start) * 1000, (decode - forward) * 1000,
                 (end - decode) * 1000, images=images)

    def summary(self):
        return {
            "measured_images": self.sample_count,
            "warmup": self.warmup,
            "mean_ms_per_image": {
                stage: total / self.sample_count if self.sample_count else None
                for stage, total in self.totals.items()
            },
        }

    def metrics(self):
        return {
            f"{stage}_ms_per_image": value
            for stage, value in self.summary()["mean_ms_per_image"].items()
            if value is not None
        }

    def save(self, output, model=None, engine=None, device=None, load_ms=None):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        report = {"model": str(model) if model else None, "engine": engine,
                  "device": str(device) if device is not None else None,
                  "load_ms": load_ms, **self.summary()}
        (output / "timings.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[INFO] Timing averages ({self.sample_count} images, first pass excluded):")
        for stage, elapsed in report["mean_ms_per_image"].items():
            print(f"  {stage}: {elapsed:.3f} ms/image" if elapsed is not None else f"  {stage}: n/a")
