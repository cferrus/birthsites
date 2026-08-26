"""Galactic star-formation history and position sampling.

Time is parameterised by ``T``, elapsed Myr since the birth of the Galaxy:
``T = 0`` is Galaxy formation (oldest stars) and ``T = 13583`` is the present
day (youngest stars). This is the reverse of stellar age; see
``SFHBase.age_at`` and ``SFHBase.T_from_age``.
"""

from .core import SFHBase
from .sampling import PositionSampler

__all__ = ["SFHBase", "PositionSampler", "SFHPlotter"]


def __getattr__(name):
    if name == "SFHPlotter":
        from .plotting import SFHPlotter
        return SFHPlotter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
