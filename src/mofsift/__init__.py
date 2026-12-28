"""mofsift: from a folder of CIF files, or a set of building blocks, to a table you can decide with.

    import mofsift as ms

    run = ms.screen("cifs/", workdir="work", descriptors=["composition"])

The names below are loaded when they are first used (``mofsift.api``), so ``import mofsift`` costs
nothing and never imports PyTorch, a model or an optional program.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.1.0.dev0"

if TYPE_CHECKING:  # pragma: no cover
    from mofsift.api import (
        ConfigError,
        GenerateError,
        MissingToolError,
        RunnerError,
        Screening,
        example_cifs,
        example_expected,
        load,
        screen,
    )

__all__ = [
    "ConfigError",
    "GenerateError",
    "MissingToolError",
    "RunnerError",
    "Screening",
    "__version__",
    "example_cifs",
    "example_expected",
    "load",
    "screen",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from mofsift import api

        return getattr(api, name)
    raise AttributeError(f"module 'mofsift' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
