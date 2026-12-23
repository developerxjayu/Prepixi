"""Root configuration shim.

The canonical implementation lives in :mod:`prepixi.config`; this module
re-exports it so ``main.py`` (and operators) can simply ``import config``
at the repository root, as the project layout suggests.
"""

from prepixi.config import Config, ConfigError, load_config  # noqa: F401

__all__ = ["Config", "ConfigError", "load_config"]
