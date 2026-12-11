import sys
from pathlib import Path

from pytest import approx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inference_timing import InferenceTimings


def test_timing_excludes_first_forward_and_weights_batches():
    timings = InferenceTimings()
    timings.add(500, 300, 100, images=2)
    single = timings.summary()
    assert single["measured_images"] == 0
    assert single["mean_ms_per_image"]["inference"] is None

    timings.add(6, 12, 3, images=2)
    timings.add(3, 6, 3, images=1)
    report = timings.summary()
    assert report["measured_images"] == 3
    assert report["warmup"]["images"] == 2
    assert report["warmup"]["milliseconds"]["inference"] == 300
    assert report["mean_ms_per_image"] == approx(
        {"preprocessing": 3, "inference": 6, "postprocessing": 2}
    )
