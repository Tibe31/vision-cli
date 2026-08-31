"""Compatibility shim: restore ``torch.load``'s pre-2.6 default for anomalib.

PyTorch 2.6 flipped the default of ``torch.load(..., weights_only=...)`` from
``False`` to ``True``. anomalib 0.7 predates that change and calls ``torch.load``
with no argument to restore a Lightning checkpoint (``utils/callbacks/
model_loader.py``, ``deploy/inferencers``), so loading now fails with::

    _pickle.UnpicklingError: Weights only load failed ...
    Unsupported global: GLOBAL omegaconf.dictconfig.DictConfig

Allowlisting the globals (``torch.serialization.add_safe_globals``) is not an
option here: the checkpoint's OmegaConf metadata embeds ``typing.Any``, which
``add_safe_globals`` rejects (``'_SpecialForm' object has no attribute
'__qualname__'``). So the wrappers restore the old default instead.

``weights_only=False`` unpickles arbitrary objects, so it is only safe for
trusted files — which is the case here: these checkpoints are produced by this
platform's own training. Call :func:`allow_full_checkpoint_load` **before**
handing control to anomalib.
"""

import torch

_PATCHED = False


def allow_full_checkpoint_load() -> None:
    """Make ``torch.load`` default to ``weights_only=False`` (idempotent).

    An explicit ``weights_only`` passed by a caller still wins.
    """
    global _PATCHED
    if _PATCHED:
        return
    original = torch.load

    def _load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = _load
    _PATCHED = True
