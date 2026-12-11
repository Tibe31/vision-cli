"""Unit tests for the unified dataset splitter (scripts/data_splitter.py).

The splitter links files without decoding them, so plain files with image
extensions are enough.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS_PATH = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH))

import config_paths  # noqa: E402
import data_splitter  # noqa: E402
from data_splitter import (  # noqa: E402
    _partition,
    split_class_folders,
    split_paired_folders,
)


def _touch(path: Path, content: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


# ---------------------------------------------------------------------------
# Core engine
# ---------------------------------------------------------------------------

def test_partition_is_deterministic():
    items = [f"img_{i}" for i in range(20)]
    a = _partition(items, 0.2, 0.1, seed=7)
    b = _partition(items, 0.2, 0.1, seed=7)
    assert a == b
    # a different seed gives a different shuffle (with 20 items, virtually certain)
    c = _partition(items, 0.2, 0.1, seed=8)
    assert a != c


def test_partition_counts_and_no_loss():
    items = list(range(10))
    parts = _partition(items, 0.2, 0.1, seed=1)
    assert len(parts["val"]) == 2 and len(parts["test"]) == 1 and len(parts["train"]) == 7
    # no element lost or duplicated
    assert sorted(parts["train"] + parts["val"] + parts["test"]) == items


def test_partition_guarantees_val_item():
    # 3 items with val 10% -> int() would give 0, but val must not be empty
    parts = _partition(["a", "b", "c"], 0.1, 0.0, seed=1)
    assert len(parts["val"]) == 1
    # ...unless val_ratio is 0
    parts = _partition(["a", "b", "c"], 0.0, 0.0, seed=1)
    assert parts["val"] == [] and len(parts["train"]) == 3


def test_partition_rescales_when_ratios_exceed_one():
    parts = _partition(list(range(10)), 0.6, 0.6, seed=1)
    assert parts["train"] == []
    assert len(parts["val"]) + len(parts["test"]) == 10


# ---------------------------------------------------------------------------
# Paired-folders layout (object detection / segmentation)
# ---------------------------------------------------------------------------

def test_split_paired_folders_labels(tmp_path):
    src = tmp_path / "dataset"
    for i in range(10):
        _touch(src / "images" / f"img_{i}.png")
        if i != 0:  # img_0 is a negative sample: no label
            _touch(src / "labels" / f"img_{i}.txt")

    out = split_paired_folders(
        src, tmp_path / "out", companion="labels",
        companion_for=lambda p: p.stem + ".txt",
        val_ratio=0.2, test_ratio=0.0, seed=42,
    )

    n_imgs = sum(len(list((out[s] / "images").iterdir())) for s in ("train", "val", "test"))
    n_lbls = sum(len(list((out[s] / "labels").iterdir())) for s in ("train", "val", "test"))
    assert n_imgs == 10
    assert n_lbls == 9  # the negative sample has no label, but its image is kept
    assert len(list((out["val"] / "images").iterdir())) == 2
    for split in out.values():
        for folder in ("images", "labels"):
            for path in (split / folder).iterdir():
                assert path.samefile(src / folder / path.name)


def test_split_rejects_jpeg_that_ultralytics_would_modify(tmp_path):
    source = tmp_path / "dataset"
    image = source / "images" / "truncated.jpg"
    image.parent.mkdir(parents=True)
    original = b"\xff\xd8truncated JPEG"
    image.write_bytes(original)

    with pytest.raises(ValueError, match="JPEG has a missing end marker"):
        split_paired_folders(
            source, tmp_path / "out", companion="labels",
            companion_for=lambda p: p.with_suffix(".txt").name,
            val_ratio=0.0, test_ratio=0.0,
        )

    assert image.read_bytes() == original


def test_split_paired_folders_masks_png_only(tmp_path):
    src = tmp_path / "dataset"
    for i in range(4):
        _touch(src / "images" / f"img_{i}.png")
        _touch(src / "masks" / f"img_{i}.png")
    _touch(src / "images" / "ignored.jpg")  # filtered out by extensions

    out = split_paired_folders(
        src, tmp_path / "out", companion="masks",
        companion_for=lambda p: p.name,
        val_ratio=0.25, test_ratio=0.0, seed=42, extensions={".png"},
    )
    all_images = [p.name for s in ("train", "val", "test")
                  for p in (out[s] / "images").iterdir()]
    assert len(all_images) == 4 and "ignored.jpg" not in all_images
    # masks keep the same basename as their image
    for split in ("train", "val"):
        for img in (out[split] / "images").iterdir():
            assert img.samefile(src / "images" / img.name)
            assert (out[split] / "masks" / img.name).samefile(src / "masks" / img.name)


def test_split_paired_folders_output_is_recreated(tmp_path):
    src = tmp_path / "dataset"
    _touch(src / "images" / "img_0.png")
    _touch(src / "labels" / "img_0.txt")
    stale = _touch(tmp_path / "out" / "train" / "images" / "stale.png")

    split_paired_folders(
        src, tmp_path / "out", companion="labels",
        companion_for=lambda p: p.stem + ".txt",
        val_ratio=0.0, test_ratio=0.0, seed=42,
    )
    assert not stale.exists()  # stale files from a previous split never leak


# ---------------------------------------------------------------------------
# Class-folders layout (classification)
# ---------------------------------------------------------------------------

def test_split_class_folders_stratified(tmp_path):
    src = tmp_path / "dataset"
    for cls, n in (("cane", 8), ("gatto", 4)):
        for i in range(n):
            _touch(src / cls / f"{cls}_{i}.png")

    out = split_class_folders(src, tmp_path / "out", val_ratio=0.25, test_ratio=0.0, seed=42)

    # stratified: each class keeps its own ratio and val is never empty
    assert len(list((out["val"] / "cane").iterdir())) == 2
    assert len(list((out["val"] / "gatto").iterdir())) == 1
    assert len(list((out["train"] / "cane").iterdir())) == 6
    assert len(list((out["train"] / "gatto").iterdir())) == 3
    for split in out.values():
        for image in split.glob("*/*.png"):
            assert image.samefile(src / image.parent.name / image.name)


def test_split_class_folders_min_val_per_class(tmp_path):
    src = tmp_path / "dataset"
    _touch(src / "solo" / "one.png")
    _touch(src / "solo" / "two.png")
    out = split_class_folders(src, tmp_path / "out", val_ratio=0.1, test_ratio=0.0, seed=42)
    assert len(list((out["val"] / "solo").iterdir())) == 1


# ---------------------------------------------------------------------------
# Per-task entry points
# ---------------------------------------------------------------------------

@pytest.fixture
def project(tmp_path, monkeypatch):
    """A fake commessa/modello project rooted in a temp PATHS['data']."""
    monkeypatch.setitem(config_paths.PATHS, "data", str(tmp_path))
    root = tmp_path / "C1" / "st1"
    return root


def test_perform_auto_split_od(project):
    for i in range(6):
        _touch(project / "dataset" / "images" / f"i{i}.png")
        _touch(project / "dataset" / "labels" / f"i{i}.txt")
    cfg = {"auto_split": {"enabled": True, "output_dir": "tmp_split",
                          "val_split": 0.34, "test_split": 0.0}}
    args = SimpleNamespace(project_number="C1", station_number="st1")

    train_dir, val_dir, test_dir = data_splitter.perform_auto_split(cfg, args)
    assert Path(train_dir).name == "images" and "tmp_split" in train_dir
    assert len(list(Path(val_dir).iterdir())) == 2
    assert len(list(Path(train_dir).iterdir())) == 4


def test_perform_auto_split_disabled_passthrough():
    cfg = {"auto_split": {"enabled": False}, "train_dir": "t", "val_dir": "v", "test_dir": None}
    got = data_splitter.perform_auto_split(cfg, SimpleNamespace())
    assert got == ("t", "v", None)


def test_isolated_split_reopens_from_manifest_and_releases_links(project, monkeypatch):
    from split_storage import input_scope, run_split_dir

    source = project / "dataset"
    image = _touch(source / "images" / "sample.png")
    _touch(source / "labels" / "sample.txt")
    run = project.parent / "runs" / "train_example"
    run.mkdir(parents=True)
    monkeypatch.setenv("VISION_RUN_DIR", str(run))
    args = SimpleNamespace(project_number="C1", station_number="st1")
    config = {"auto_split": {"enabled": True, "val_split": 0.0}}
    with input_scope():
        train, _, _ = data_splitter.perform_auto_split(config, args)
        assert (Path(train) / image.name).samefile(image)
    assert not Path(train).exists()
    assert [p.name for p in run.iterdir()] == ["split.json"]
    _touch(source / "images" / "later.png")
    with input_scope():
        split = run_split_dir(project, run)
        assert (split / "train/images/sample.png").samefile(image)
        assert (split / "val/labels").is_dir()
        assert not (split / "train/images/later.png").exists()
    assert not split.exists()


def test_perform_classification_auto_split(project):
    for cls in ("0", "1"):
        for i in range(5):
            _touch(project / "dataset" / cls / f"{cls}_{i}.png")
    cfg = {"auto_split": {"enabled": True, "val_split": 0.2, "test_split": 0.0}}

    train_dir, val_dir, _ = data_splitter.perform_classification_auto_split(cfg, "C1", "st1")
    for cls in ("0", "1"):
        assert len(list((Path(val_dir) / cls).iterdir())) == 1
        assert len(list((Path(train_dir) / cls).iterdir())) == 4


def test_perform_segmentation_auto_split(project):
    for i in range(5):
        _touch(project / "dataset" / "images" / f"i{i}.png")
        _touch(project / "dataset" / "masks" / f"i{i}.png")
    cfg = {"auto_split": {"enabled": True, "source_dir": "", "output_dir": "tmp_split"},
           "split_ratios": {"train": 0.8, "val": 0.2, "test": 0.0}}

    splits_dir = data_splitter.perform_segmentation_auto_split(cfg, project / "dataset")
    assert splits_dir is not None
    splits_dir = Path(splits_dir)
    assert splits_dir == project / "dataset" / "tmp_split"
    assert len(list((splits_dir / "val" / "images").iterdir())) == 1
    assert len(list((splits_dir / "train" / "masks").iterdir())) == 4
