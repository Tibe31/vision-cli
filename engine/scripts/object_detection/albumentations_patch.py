"""Make Ultralytics use the `albumentations:` pipeline from the project config.

Ultralytics *does* integrate albumentations, but with a **hard-coded** list
(``Blur``/``MedianBlur``/``ToGray``/``CLAHE`` at ``p=0.01``) built inside
``ultralytics.data.augment.Albumentations.__init__``; it never looks at the user's
config. Installing the package alone therefore changes training silently and still
ignores ``config.yaml``.

There is no public hook for this, so :func:`apply` swaps that class for a subclass
that builds ``self.transform`` from the config instead. Everything else — when the
pipeline runs, how boxes are fed to it — stays Ultralytics' own code.

Because this leans on an internal class, :func:`apply` fails loudly if the
attribute is missing, and a test pins the contract against the installed version.
"""

import os
import sys

import albumentations as A

scripts_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if scripts_dir not in sys.path:
    sys.path.append(scripts_dir)

import albumentations_builder as ab  # noqa: E402 — needs the sys.path bootstrap above


class UltralyticsPatchError(RuntimeError):
    """Ultralytics no longer exposes the hook this patch relies on."""


# Pipeline installed by `apply`, read back by the replacement __init__ below.
# Module-level on purpose: see _patched_init.
_STATE: dict = {"transforms": [], "spatial": False}


def _patched_init(self, p: float = 1.0) -> None:
    """Replacement for ``Albumentations.__init__`` that uses the configured pipeline.

    A subclass would have been tidier, but Ultralytics' dataset — transforms
    included — is **pickled** to the DataLoader workers (spawn on Windows), and a
    class created inside a function cannot be pickled. Replacing the method on the
    real class keeps the type importable by reference, so the instances still
    travel to the workers.

    Deliberately does not call the original ``__init__``: it would build, and log,
    the very hard-coded pipeline being replaced. The inherited ``__call__`` only
    reads the three attributes set here — ``_check_call_contract`` enforces that.
    """
    transforms = _STATE["transforms"]
    spatial = _STATE["spatial"]
    self.p = p
    self.contains_spatial = spatial
    self.transform = (
        A.Compose(transforms,
                  bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]))
        if spatial else A.Compose(transforms)
    )
    # albumentations>=1.4.21 needs this for deterministic transforms; mirrors what
    # the original does. torch is imported here rather than at module scope so the
    # config checks in `apply` stay importable (and unit-testable) without torch.
    if hasattr(self.transform, "set_random_seed"):
        import torch
        self.transform.set_random_seed(torch.initial_seed())


def apply(config_list, *, segmentation: bool) -> str:
    """Install the config-driven pipeline into Ultralytics. Returns a log summary.

    Args:
        config_list: the ``albumentations:`` section of the project config.
        segmentation: True for ``-seg`` models. Ultralytics' albumentations step
            updates **boxes only** (its own code carries a "TODO: add supports of
            segments and keypoints"), so a geometry-changing transform would leave
            the polygons pointing at the un-transformed pixels. That silently
            corrupts the masks, so it is refused instead.

    Raises:
        albumentations_builder.AugmentationConfigError: the config could not be
            turned into transforms.
        UltralyticsPatchError: a spatial transform was requested for a
            segmentation model, or Ultralytics changed the class this relies on.
    """
    transforms = ab.build_transforms(config_list)
    if not transforms:
        return ""

    if segmentation and ab.contains_spatial(transforms):
        raise UltralyticsPatchError(
            "the 'albumentations' config contains a geometry-changing (spatial) transform, "
            "but Ultralytics only updates the bounding boxes in this step — the segmentation "
            "polygons would keep pointing at the un-transformed pixels and the masks would be "
            "silently corrupted.\n"
            "  Use image-only transforms here (blur, noise, colour, dropout, ...) and take the "
            "geometric augmentation from 'hyperparameters' (degrees, scale, translate, "
            "fliplr, ...), which Ultralytics applies to masks correctly.")

    from ultralytics.data import augment

    base = getattr(augment, "Albumentations", None)
    if base is None:
        raise UltralyticsPatchError(
            "ultralytics.data.augment.Albumentations not found: this Ultralytics version no "
            "longer exposes the hook the custom augmentation pipeline relies on.")

    _check_call_contract(base)
    _STATE["transforms"] = transforms
    _STATE["spatial"] = ab.contains_spatial(transforms)
    base.__init__ = _patched_init
    return ab.describe(transforms)


# The replacement sets only these; the inherited __call__ must not need more.
_PROVIDED_ATTRIBUTES = {"p", "transform", "contains_spatial"}


def _check_call_contract(base) -> None:
    """Fail loudly if the inherited ``__call__`` reads attributes we don't set.

    The subclass skips ``super().__init__()`` (it would build and log the very
    pipeline being replaced), so it must provide everything ``__call__`` touches.
    An Ultralytics upgrade that reads one more attribute would otherwise surface
    as a confusing ``AttributeError`` in the middle of a training run.
    """
    import inspect
    import re

    try:
        source = inspect.getsource(base.__call__)
    except (OSError, TypeError):  # no source available — nothing to check
        return

    used = set(re.findall(r"self\.(\w+)", source))
    missing = used - _PROVIDED_ATTRIBUTES
    if missing:
        raise UltralyticsPatchError(
            f"this Ultralytics version's Albumentations.__call__ also reads "
            f"{sorted(missing)}, which the custom-augmentation patch does not set. "
            "Update albumentations_patch._patched_init to set them before using the "
            "'albumentations' config section.")
