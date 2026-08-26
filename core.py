"""Base class: T normalisation and deterministic SFH lookups."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .data import (
    BULGE_FRAC, DISC_NORM, R_MAX, SFR_R_disc, SFR_disc, SFR_max, SFR_t,
    SFR_tot, SFR_tot_bulge, SFR_tot_disc, SFR_tot_int, T_MAX, T_MIN,
    T_PRESENT,
)


class SFHBase:
    """Star-formation-history lookups on the Nelemans et al. (2004) grid.

    **Time convention.** By default ``T`` is time elapsed since the birth of
    the Galaxy, in Myr, running forward:

    ===============  ================================================
    ``T = 0``        Galaxy formation. Stars born here are the OLDEST.
    ``T = 13583``    Present day. Stars born here are the YOUNGEST.
    ===============  ================================================

    Set ``T_descending=True`` to reverse this, so that ``T`` counts backward
    from the present day and is numerically equal to stellar age: ``T = 13583``
    is then the oldest and ``T = 0`` the youngest. Pipelines that index time
    as ``galaxy_age - t`` should use this and pass their values unmodified.
    The flag affects *every* method that takes or returns a ``T``, including
    :meth:`age_at` and the plotting axes, so the package speaks whichever
    convention you chose throughout.

    Every public method accepts a scalar or array-like ``T`` and returns a
    1-D array of ``len(T)``. There is no disc star formation at Galaxy
    formation, so sampling methods raise at that end of the range.

    Parameters
    ----------
    seed : int, optional
        Seed for the internal generator. Ignored if ``rng`` is given.
    rng : np.random.Generator, optional
        Supply your own generator to share state with a wider pipeline.
    clip : bool, default True
        Clip out-of-range T to the grid edges instead of raising.
    T_descending : bool, default False
        Interpret ``T`` as counting backward from the present day.
    t_present : float, optional
        Age of the Galaxy in Myr, used as the pivot for the descending
        convention and for age conversions.
    """

    def __init__(self, seed: int = 42, rng=None, clip: bool = True,
                 T_descending: bool = False, t_present: float = T_PRESENT):
        self.rng = rng if rng is not None else np.random.default_rng(seed)
        self.clip = bool(clip)
        self.T_descending = bool(T_descending)
        self.t_present = float(t_present)
        self._sfr = RegularGridInterpolator(
            (SFR_t, SFR_R_disc), SFR_disc,
            method="linear", bounds_error=False, fill_value=0.0,
        )

    # -- input handling ----------------------------------------------------

    @staticmethod
    def _coerce(T) -> np.ndarray:
        """Array-ify without validating or converting convention."""
        T = np.atleast_1d(np.asarray(T, dtype=np.float64)).ravel()
        if T.size == 0:
            raise ValueError("T is empty.")
        if not np.all(np.isfinite(T)):
            raise ValueError("T contains non-finite values.")
        return T

    def _prepared(self, T) -> np.ndarray:
        """Coerce and range-check T already expressed in forward time.

        Internal call path: methods that receive an array from another public
        method must use this, never ``_as_T``, or the descending flip is
        applied twice.
        """
        T = self._coerce(T)
        if self.clip:
            return np.clip(T, T_MIN, T_MAX)
        if T.min() < T_MIN or T.max() > T_MAX:
            sense = ("counting backward from the present day"
                     if self.T_descending
                     else "counting forward from Galaxy formation")
            raise ValueError(
                f"T outside the tabulated range [{T_MIN:g}, {T_MAX:g}] Myr. "
                f"This instance reads T as {sense}; if your values use the "
                "other sense, flip T_descending rather than converting by "
                "hand. Pass clip=True to clamp."
            )
        return T

    def _as_T(self, T) -> np.ndarray:
        """Public entry point: convert user-convention T to forward time."""
        T = self._coerce(T)
        if self.T_descending:
            T = self.t_present - T
        return self._prepared(T)

    @staticmethod
    def _as_R(R, n: int) -> np.ndarray:
        """Coerce R to a 1-D array broadcast against n values of T."""
        R = np.atleast_1d(np.asarray(R, dtype=np.float64)).ravel()
        if R.size == 1:
            R = np.repeat(R, n)
        elif R.size != n:
            raise ValueError(f"R has length {R.size}, expected 1 or {n}.")
        return R

    # -- time convention ---------------------------------------------------

    def age_at(self, T):
        """Present-day age in Myr of a system born at ``T``.

        Under the descending convention ``T`` already *is* the age, so this is
        the identity. Shape-preserving and unvalidated: it is a pure affine
        map, safe to hand to ``matplotlib.secondary_xaxis``.
        """
        T = np.asarray(T, dtype=np.float64)
        return np.array(T) if self.T_descending else self.t_present - T

    def T_from_age(self, age):
        """Birth time ``T`` of a system with present-day ``age`` in Myr.

        Inverse of :meth:`age_at`, in whichever convention this instance uses.
        """
        age = np.asarray(age, dtype=np.float64)
        return np.array(age) if self.T_descending else self.t_present - age

    @property
    def T_label(self) -> str:
        """Axis label naming the active convention."""
        return ("T [Myr before present]" if self.T_descending
                else "T [Myr since Galaxy formation]")

    # -- deterministic lookups --------------------------------------------

    def _sfr_disc(self, T: np.ndarray, R) -> np.ndarray:
        """Disc SFR at forward-time ``T``; assumes T already converted."""
        R = self._as_R(R, T.size)
        out = self._sfr(np.column_stack((T, R)))
        return np.where((R < 0.0) | (R > R_MAX), 0.0, out)

    def sfr_disc(self, T, R) -> np.ndarray:
        """Disc SFR surface density at (T, R), in Msun/yr/kpc^2."""
        return self._sfr_disc(self._as_T(T), R)

    def _bulge_fraction(self, T: np.ndarray) -> np.ndarray:
        """Bulge SFR share at forward-time ``T``; assumes T converted."""
        return np.interp(T, SFR_t, BULGE_FRAC)

    def bulge_fraction(self, T) -> np.ndarray:
        """Fraction of the total SFR contributed by the bulge at T."""
        return self._bulge_fraction(self._as_T(T))

    def disc_norm(self, T) -> np.ndarray:
        """Azimuthally integrated disc normalisation at T."""
        return np.interp(self._as_T(T), SFR_t, DISC_NORM)

    def total_sfr(self, T, component: str = "total") -> np.ndarray:
        """Total SFR at T for 'total', 'disc' or 'bulge'."""
        table = {"total": SFR_tot, "disc": SFR_tot_disc,
                 "bulge": SFR_tot_bulge}
        if component not in table:
            raise ValueError(
                f"component must be one of {sorted(table)}, got {component!r}."
            )
        return np.interp(self._as_T(T), SFR_t, table[component])

    def cumulative_mass(self, T) -> np.ndarray:
        """Stellar mass formed up to T, in Msun."""
        return np.interp(self._as_T(T), SFR_t, SFR_tot_int)

    def sfr_max(self, T) -> np.ndarray:
        """Envelope of the disc SFR at T, for rejection sampling."""
        return np.interp(self._as_T(T), SFR_t, SFR_max)

    # -- convenience -------------------------------------------------------

    def __repr__(self) -> str:
        sense = "descending" if self.T_descending else "ascending"
        return (f"{type(self).__name__}(T range=[{T_MIN:g}, {T_MAX:g}] Myr "
                f"{sense}, R max={R_MAX:g} kpc, clip={self.clip})")
