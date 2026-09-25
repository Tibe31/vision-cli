"""Build an albumentations pipeline from the declarative `config.yaml` format.

Shared by every task that lets the user describe augmentations in YAML, so the
format is identical across tasks (``scripts/`` is on ``PYTHONPATH`` in each task
environment). The format mirrors albumentations' own class names::

    augmentation:            # segmentation
    albumentations:          # object detection / YOLO-seg
      - name: GaussianBlur
        blur_limit: [3, 7]
        p: 0.1
      - name: OneOf
        p: 0.8
        transforms:
          - name: RandomBrightnessContrast
            p: 0.6
          - name: RandomGamma
            p: 0.4

Rules: ``name`` is the albumentations class name; every other key is passed to it
as a keyword argument; ``OneOf`` / ``Compose`` / ``Sequential`` nest through
``transforms``. Mistakes raise :class:`AugmentationConfigError` with the offending
entry named, rather than failing deep inside a training run.
"""

import warnings

import albumentations as A

_CONTAINERS = {"OneOf", "Compose", "Sequential", "SomeOf"}
_CONTAINER_DEFAULT_P = {"OneOf": 0.5, "SomeOf": 0.5, "Compose": 1.0, "Sequential": 1.0}


class AugmentationConfigError(ValueError):
    """A declarative augmentation entry could not be turned into a transform."""


def build_transform(entry):
    """Build a single albumentations transform from one config entry."""
    if not isinstance(entry, dict):
        raise AugmentationConfigError(
            f"each augmentation entry must be a mapping with a 'name' key, got: {entry!r}")
    if "name" not in entry:
        raise AugmentationConfigError(f"augmentation entry without a 'name' key: {entry!r}")

    name = str(entry["name"])
    params = {k: v for k, v in entry.items() if k not in ("name", "transforms")}

    if name in _CONTAINERS:
        children = entry.get("transforms")
        if not children:
            raise AugmentationConfigError(f"'{name}' requires a non-empty 'transforms' list")
        params.setdefault("p", _CONTAINER_DEFAULT_P[name])
        return getattr(A, name)([build_transform(c) for c in children], **params)

    transform_cls = getattr(A, name, None)
    if transform_cls is None:
        raise AugmentationConfigError(
            f"unknown albumentations transform '{name}' "
            "(check the spelling against the albumentations API)")
    try:
        # albumentations only *warns* about unknown keyword arguments and then
        # drops them, so a typo'd parameter would be silently ignored — the exact
        # failure mode this declarative format exists to remove. Promote it.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            transform = transform_cls(**params)
    except TypeError as exc:
        raise AugmentationConfigError(f"invalid parameters for '{name}': {exc}") from None

    for warning in caught:
        if "not valid for transform" in str(warning.message):
            raise AugmentationConfigError(f"'{name}': {warning.message}")
    return transform


def build_transforms(config_list):
    """Build the list of transforms described by ``config_list`` (may be empty/None)."""
    if not config_list:
        return []
    if not isinstance(config_list, list):
        raise AugmentationConfigError(
            f"the augmentation config must be a list of entries, got {type(config_list).__name__}")
    return [build_transform(entry) for entry in config_list]


def contains_spatial(transforms) -> bool:
    """True if any transform (recursively) also moves geometry, not just pixels.

    albumentations' own class hierarchy is the source of truth: ``DualTransform``
    subclasses alter boxes/masks, ``ImageOnlyTransform`` ones don't. Callers need
    this to decide whether bounding boxes must be handed to the pipeline — and,
    for tasks whose consumer only updates boxes, to refuse geometry-changing
    transforms outright.
    """
    for transform in transforms:
        inner = getattr(transform, "transforms", None)
        if inner:  # a container (OneOf/Compose/...): look inside
            if contains_spatial(inner):
                return True
        elif isinstance(transform, A.DualTransform):
            return True
    return False


def describe(transforms) -> str:
    """One-line, human-readable summary of a built pipeline (for logs)."""
    return ", ".join(type(t).__name__ for t in transforms) or "(none)"
