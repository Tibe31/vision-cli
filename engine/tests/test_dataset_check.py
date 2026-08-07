import sys
from pathlib import Path

SCRIPTS_PATH = Path(__file__).parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH))

import dataset_check as dc


def _img(path: Path):
    # Write a real (tiny) image so the optional Pillow integrity check — active
    # in the tests env — sees valid files. Format is inferred from the suffix.
    path.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    Image.new("RGB", (8, 8), (127, 127, 127)).save(path)


def test_yolo_dataset_clean(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    _img(images / "a.jpg")
    (labels).mkdir(parents=True, exist_ok=True)
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    r = dc.check_yolo_dataset(images, labels, num_classes=1, segmentation=False)
    assert r.ok
    assert r.stats["images"] == 1 and r.stats["labels"] == 1


def test_yolo_dataset_flags_bad_class_and_coords(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    _img(images / "a.jpg")
    _img(images / "b.jpg")
    labels.mkdir(parents=True, exist_ok=True)
    (labels / "a.txt").write_text("5 0.5 0.5 0.2 0.2\n", encoding="utf-8")   # class out of range
    (labels / "b.txt").write_text("0 1.5 0.5 0.2 0.2\n", encoding="utf-8")   # coord > 1
    r = dc.check_yolo_dataset(images, labels, num_classes=2, segmentation=False)
    assert not r.ok
    joined = "\n".join(r.errors)
    assert "out of range" in joined and "not normalized" in joined


def test_yolo_dataset_orphans_and_missing_are_warnings(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    _img(images / "a.jpg")          # image without label -> warning
    labels.mkdir(parents=True, exist_ok=True)
    (labels / "ghost.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")  # orphan label
    r = dc.check_yolo_dataset(images, labels, num_classes=1, segmentation=False)
    assert r.ok  # these are warnings, not errors
    joined = "\n".join(r.warnings)
    assert "without a label" in joined and "without a matching image" in joined


def test_yolo_seg_requires_polygon(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    _img(images / "a.jpg")
    labels.mkdir(parents=True, exist_ok=True)
    (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")  # 4 coords, not a polygon
    r = dc.check_yolo_dataset(images, labels, num_classes=1, segmentation=True)
    assert not r.ok
    assert any("polygon" in e for e in r.errors)


def test_classification_mismatch_is_warning_but_too_few_is_error(tmp_path):
    _img(tmp_path / "cane" / "1.jpg")
    r = dc.check_classification_dataset(tmp_path, num_classes=2)
    assert not r.ok  # only one class folder
    assert any("at least 2" in e for e in r.errors)

    _img(tmp_path / "gatto" / "1.jpg")
    r2 = dc.check_classification_dataset(tmp_path, num_classes=3)  # config says 3, folders = 2
    assert r2.ok
    assert any("num_classes=3" in w for w in r2.warnings)


def test_segmentation_missing_mask_and_non_png(tmp_path):
    images, masks = tmp_path / "images", tmp_path / "masks"
    _img(images / "a.png")
    _img(images / "b.jpg")  # non-PNG -> warning (datamodule loads only .png)
    masks.mkdir(parents=True, exist_ok=True)
    # a.png has no mask -> warning
    r = dc.check_segmentation_dataset(images, masks)
    assert r.ok
    joined = "\n".join(r.warnings)
    assert "non-PNG" in joined and "without a mask" in joined


def test_missing_folders_are_errors(tmp_path):
    r = dc.check_yolo_dataset(tmp_path / "nope", tmp_path / "labels", 1, False)
    assert not r.ok
    assert any("Images folder missing" in e for e in r.errors)


def test_corrupt_image_flagged_when_pillow_present(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    (images / "bad.png").write_bytes(b"not-a-real-image")
    (labels / "bad.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    r = dc.check_yolo_dataset(images, labels, num_classes=1, segmentation=False)
    try:
        import PIL  # noqa: F401
    except ImportError:
        assert str(r.stats.get("corruption check", "")).startswith("skipped")
    else:
        assert not r.ok and any("corrupt" in e for e in r.errors)


def test_dispatch_selects_checker(tmp_path):
    # A YOLO project routes to the YOLO checker (dataset/images + dataset/labels).
    _img(tmp_path / "dataset" / "images" / "a.jpg")
    (tmp_path / "dataset" / "labels").mkdir(parents=True, exist_ok=True)
    r = dc.check_dataset("object_detection", tmp_path, {"names": {0: "x"}})
    assert "images" in r.stats
