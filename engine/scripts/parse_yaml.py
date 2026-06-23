"""Backward-compatibility shim — use ``model_selector.py`` instead.

This module is kept so that any existing external references or cached
BAT scripts that call ``parse_yaml.py`` continue to work.  All logic now
lives in :mod:`model_selector`.
"""

# Re-export the public API unchanged.
from model_selector import select_model_from_yaml  # noqa: F401

if __name__ == "__main__":
    import sys
    from model_selector import select_model_from_yaml as _main_fn

    if len(sys.argv) == 2:
        _main_fn(sys.argv[1])
    else:
        sys.exit(1)
