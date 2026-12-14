"""Regression checks for RF-DETR pretrained demo timing output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from object_detection_rfdetr.demo import _print_inference_average


def test_demo_average_excludes_first_successful_inference(capsys):
    _print_inference_average([1297.1, 20.0, 16.0, 16.0, 16.7, 17.2, 19.3])

    assert capsys.readouterr().out.strip() == (
        "[INFO] Average inference: 17.5 ms/image over 6 images "
        "(first image excluded as warm-up)."
    )


def test_demo_average_needs_a_measured_image(capsys):
    _print_inference_average([1297.1])

    assert capsys.readouterr().out.strip() == (
        "[INFO] Average inference: n/a (only the warm-up image was processed)."
    )
