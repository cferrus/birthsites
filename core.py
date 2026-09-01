"""Base class: T normalisation and deterministic SFH lookups."""

from __future__ import annotations

import astropy.units as u
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import RegularGridInterpolator

from .data import (
    BULGE_FRAC, DISC_NORM, R_MAX, SFR_R_disc, SFR_disc, SFR_max, SFR_t,
    SFR_tot, SFR_tot_bulge, SFR_tot_disc, SFR_tot_int, T_MAX, T_MIN,
    T_PRESENT,
)

# ---------------------------------------------------------------------------
# Canonical units
# ---------------------------------------------------------------------------
# Every public method returns a Quantity carrying one of these. Internals work
# on bare float64 in exactly these units, so a unit only ever appears at the
# boundary: attached on the way out, stripped on the way in.
U_TIME = u.Myr                              # tabulated time axis
U_LENGTH = u.kpc                            # Galactocentric radius
U_MASS = u.Msun                             # stellar mass
U_SFR = u.Msun / u.Myr                      # total star formation rate
U_SFR_SURF = u.Msun / u.Myr / u.kpc ** 2    # SFR surface density
U_SFR_LIN = u.Msun / u.Myr / u.kpc          # radially integrated SFR


def _value(x, unit):
    """Bare value of ``x`` in ``unit``; passes plain numbers through.

    Lets this module accept the tables from ``data`` whether or not they carry
    units, and lets callers pass ``T``, radii or masses either way.
    """
    if isinstance(x, u.Quantity):
        return x.to_value(unit)
    return x


# Bare-value copies of the tables. scipy's interpolators, np.interp and
# np.searchsorted are not reliably unit-aware, so every internal computation
# runs on these rather than on the imported arrays.
_T_NODES = np.asarray(_value(SFR_t, U_TIME), dtype=np.float64)
_R_NODES = np.asarray(_value(SFR_R_disc, U_LENGTH), dtype=np.float64)
_SFR_DISC = np.asarray(_value(SFR_disc, U_SFR_SURF), dtype=np.float64)
_SFR_TOT = np.asarray(_value(SFR_tot, U_SFR), dtype=np.float64)
_SFR_TOT_DISC = np.asarray(_value(SFR_tot_disc, U_SFR), dtype=np.float64)
_SFR_TOT_BULGE = np.asarray(_value(SFR_tot_bulge, U_SFR), dtype=np.float64)
_SFR_TOT_INT = np.asarray(_value(SFR_tot_int, U_MASS), dtype=np.float64)
_SFR_MAX = np.asarray(_value(SFR_max, U_SFR_SURF), dtype=np.float64)
_DISC_NORM = np.asarray(_value(DISC_NORM, U_SFR_LIN), dtype=np.float64)
_BULGE_FRAC = np.asarray(_value(BULGE_FRAC, u.dimensionless_unscaled),
                         dtype=np.float64)

_T_MIN = float(_value(T_MIN, U_TIME))
_T_MAX = float(_value(T_MAX, U_TIME))
_T_PRESENT = float(_value(T_PRESENT, U_TIME))
_R_MAX = float(_value(R_MAX, U_LENGTH))

# Accepted spellings -> (Myr per unit, canonical name for labels and messages).
# Keys are lowercase; _resolve_time_unit lowercases the input before lookup,
# so user-facing matching is case- and whitespace-insensitive.
TIME_UNITS = {
    "yr":    (1e-6, "yr"),
    "kyr":   (1e-3, "kyr"),
    "myr":   (1.0,  "Myr"),
    "gyr":   (1e3,  "Gyr"),
}


def _resolve_time_unit(unit) -> tuple[float, str]:
    """Map a unit name, or an astropy time unit, to (Myr per unit, name)."""
    if not isinstance(unit, str):                  # astropy Unit, or similar
        try:
            return float(u.Unit(unit).to(u.Myr)), str(unit)
        except Exception as exc:
            raise ValueError(
                f"Could not interpret {unit!r} as a time unit."
            ) from exc
    key = unit.strip().lower()
    if key not in TIME_UNITS:
        names = sorted({v[1] for v in TIME_UNITS.values()})
        raise ValueError(
            f"Unknown time unit {unit!r}; choose from {names}, or pass an "
            "astropy time unit."
        )
    return TIME_UNITS[key]


class SFHBase:
    """Star-formation-history lookups on the Nelemans et al. (2004) grid.

    **Time convention.** ``T`` is time elapsed since the birth of the Galaxy,
    running forward:

    ===============  ================================================
    ``T = 0``        Galaxy formation. Stars born here are the OLDEST.
    ``T = 13583``    Present day. Stars born here are the YOUNGEST.
    ===============  ================================================

    This is the opposite sense to lookback time and to stellar age: a system
    born at ``T = 13000`` Myr has an age of 583 Myr. Pipelines that index time
    backward from the present day should convert with :meth:`T_from_age`
    before passing values in.

    **Time unit.** ``T`` is read and returned in ``time_unit``, which defaults
    to Myr. Set it once at construction and pass your values as they are:
    ``time_unit="Gyr"`` makes the present day ``13.583``, ``time_unit="yr"``
    makes it ``1.3583e10``. Internals always work in Myr, matching the
    tabulated grid. This governs ``T`` only: tabulated grid. Rates follow 
    ``time_unit`` too — a kyr instance reports Msun/kyr — while masses stay in 
    Msun and lengths in kpc.

    **Units.** Every public method returns an ``astropy`` Quantity. Inputs may
    be plain numbers, read in ``time_unit`` for times and kpc for radii, or
    Quantities, in which case the unit the value carries wins and
    ``time_unit`` is ignored for that call. Use ``.to_value(unit)`` to get a
    bare array back.

    Every public method accepts a scalar or array-like ``T`` and returns a
    1-D array of ``len(T)``. There is no disc star formation at Galaxy
    formation, so sampling methods raise at that end of the range.

    Parameters
    ----------
    rng : np.random.Generator, optional
        Supply your own generator to share state with a wider pipeline.
    clip : bool, default True
        Clip out-of-range T to the grid edges instead of raising.
    t_present : float or Quantity, optional
        Age of the Galaxy, read in ``time_unit`` unless it carries its own
        unit, used as the pivot for age conversions. Defaults to 13583 Myr
        converted into ``time_unit``.
    time_unit : str, default "Myr"
        Unit in which plain-number ``T`` values are supplied and returned.
        One of 'yr', 'kyr', 'Myr', 'Gyr', or an astropy time unit.
    """

    def __init__(self, rng=None, clip: bool = True,
                 t_present: float | None = None,
                 time_unit: str = "Myr"):
        self.rng = rng if rng is not None else np.random.default_rng(725)
        self.clip = bool(clip)
        self._myr_per_unit, self.time_unit = _resolve_time_unit(time_unit)
        # t_present is supplied and reported in time_unit; the private copy is
        # always Myr, since every table and range check lives in Myr.
        if t_present is None:
            self._t_present_myr = _T_PRESENT
        elif isinstance(t_present, u.Quantity):
            self._t_present_myr = float(t_present.to_value(U_TIME))
        else:
            self._t_present_myr = float(t_present) * self._myr_per_unit
        self._sfr = RegularGridInterpolator(
            (_T_NODES, _R_NODES), _SFR_DISC,
            method="linear", bounds_error=False, fill_value=0.0,
        )

    @property
    def t_present(self) -> u.Quantity:
        """Age of the Galaxy, as a Quantity in this instance's unit."""
        return ((self._t_present_myr / self._myr_per_unit)
                * u.Unit(self.time_unit))

    # -- output units ------------------------------------------------------
    # Rates are stored internally in Msun/Myr and converted here, so a kyr
    # instance reports Msun/kyr, a Gyr instance Msun/Gyr, and so on. Masses
    # and lengths carry no time, so they are unaffected.

    @property
    def unit_time(self) -> u.UnitBase:
        """Astropy unit for times, from ``time_unit``."""
        return u.Unit(self.time_unit)

    @property
    def unit_mass(self) -> u.UnitBase:
        """Astropy unit for masses. Always Msun."""
        return U_MASS

    @property
    def unit_sfr(self) -> u.UnitBase:
        """Astropy unit for total star formation rates."""
        return U_MASS / self.unit_time

    @property
    def unit_sfr_lin(self) -> u.UnitBase:
        """Astropy unit for radially integrated star formation rates."""
        return U_MASS / self.unit_time / U_LENGTH

    @property
    def unit_sfr_surf(self) -> u.UnitBase:
        """Astropy unit for star formation rate surface densities."""
        return U_MASS / self.unit_time / U_LENGTH ** 2

    # -- unit handling -----------------------------------------------------

    def to_myr(self, T) -> u.Quantity:
        """Convert a time in this instance's unit to Myr."""
        return self._in_myr(T) * U_TIME

    def from_myr(self, T_myr) -> u.Quantity:
        """Convert a time in Myr to this instance's unit."""
        value = np.asarray(_value(T_myr, U_TIME), dtype=np.float64)
        return (value / self._myr_per_unit) * u.Unit(self.time_unit)

    @property
    def T_range(self) -> u.Quantity:
        """Tabulated ``T`` limits, as a length-2 Quantity in this unit."""
        return ((np.array([_T_MIN, _T_MAX]) / self._myr_per_unit)
                * u.Unit(self.time_unit))

    # -- input handling ----------------------------------------------------

    @staticmethod
    def _coerce(T) -> np.ndarray:
        """Array-ify without validating or converting units."""
        T = np.atleast_1d(np.asarray(T, dtype=np.float64)).ravel()
        if T.size == 0:
            raise ValueError("T is empty.")
        if not np.all(np.isfinite(T)):
            raise ValueError("T contains non-finite values.")
        return T

    def _in_myr(self, T) -> np.ndarray:
        """Bare Myr array from a Quantity or a plain value in ``time_unit``."""
        if isinstance(T, u.Quantity):
            return self._coerce(T.to_value(U_TIME))
        return self._coerce(T) * self._myr_per_unit

    def _prepared(self, T) -> np.ndarray:
        """Coerce and range-check T already expressed in bare Myr.

        Internal call path: methods that receive an array from another public
        method must use this, never ``_as_T``, or the unit conversion is
        applied twice.
        """
        T = self._coerce(T)
        if self.clip:
            return np.clip(T, _T_MIN, _T_MAX)
        if T.min() < _T_MIN or T.max() > _T_MAX:
            lo, hi = self.T_range.value
            raise ValueError(
                f"T outside the tabulated range [{lo:g}, {hi:g}] "
                f"{self.time_unit}. T counts forward from Galaxy formation; "
                "if your values are ages or lookback times, convert with "
                "T_from_age, and if they are in another unit, set time_unit "
                "or pass a Quantity rather than converting by hand. Pass "
                "clip=True to clamp."
            )
        return T

    def _as_T(self, T) -> np.ndarray:
        """Public entry point: T in this unit, or a Quantity, -> bare Myr."""
        return self._prepared(self._in_myr(T))

    def _to_user(self, T_myr) -> u.Quantity:
        """Inverse of :meth:`_as_T`: bare Myr -> Quantity in this unit."""
        T_myr = np.asarray(T_myr, dtype=np.float64)
        return (T_myr / self._myr_per_unit) * u.Unit(self.time_unit)

    @staticmethod
    def _as_R(R, n: int) -> np.ndarray:
        """Coerce R to a bare kpc array broadcast against n values of T."""
        R = np.atleast_1d(np.asarray(_value(R, U_LENGTH),
                                     dtype=np.float64)).ravel()
        if R.size == 1:
            R = np.repeat(R, n)
        elif R.size != n:
            raise ValueError(f"R has length {R.size}, expected 1 or {n}.")
        return R

    # -- time convention ---------------------------------------------------

    def age_at(self, T) -> u.Quantity:
        """Present-day age of a system born at ``T``, in this instance's unit.

        Shape-preserving and unvalidated: it is a pure affine map. It returns
        a Quantity, so strip it with ``.value`` before handing it to
        ``matplotlib.secondary_xaxis``.
        """
        unit = u.Unit(self.time_unit)
        value = np.asarray(_value(T, unit), dtype=np.float64)
        return (self.t_present.value - value) * unit

    def T_from_age(self, age) -> u.Quantity:
        """Birth time ``T`` of a system with present-day ``age``.

        Inverse of :meth:`age_at`, in this instance's unit.
        """
        unit = u.Unit(self.time_unit)
        value = np.asarray(_value(age, unit), dtype=np.float64)
        return (self.t_present.value - value) * unit

    @property
    def T_label(self) -> str:
        """Axis label naming the time unit."""
        return f"T [{self.time_unit} since Galaxy formation]"

    # -- birth-time sampling ------------------------------------------------

    def SFR_Granular(self, dt=1.0) -> u.Quantity:
        """SFR on an evenly spaced grid from Galaxy formation to today.

        ``dt`` is a bin width in this instance's ``time_unit``. The grid always
        ends exactly at the present day, so if ``dt`` does not divide the
        history evenly the spacing is nudged to the nearest width that does.
        Returns SFR in Msun per ``time_unit`` at each grid point.
        """
        step = float(_value(dt, u.Unit(self.time_unit))) * self._myr_per_unit
        n = int(round(self._t_present_myr / step)) + 1
        grid = np.linspace(0.0, self._t_present_myr, n)
        return (np.interp(grid, _T_NODES, _SFR_TOT) * U_SFR).to(self.unit_sfr)

    def bin_to_T(self, bin_idx, dt=1.0) -> u.Quantity:
        """Convert bin indices to birth times in this instance's unit.

        Pass the same ``dt`` used for the draw. The true spacing is recomputed
        here rather than assumed, so a ``dt`` that doesn't divide the history
        evenly still round-trips.
        """
        step = float(_value(dt, u.Unit(self.time_unit))) * self._myr_per_unit
        n = int(round(self._t_present_myr / step)) + 1
        return self._to_user(np.asarray(bin_idx, dtype=np.float64)
                             * self._t_present_myr / (n - 1))

    def adaptive_grouping_sfh_sampling(
        self,
        primary_array: ArrayLike,
        secondary_array: ArrayLike,
        verbose: bool = True,
        tolerance: ArrayLike | float | None = None,
        rng: np.random.Generator | None = None,
        max_reported: int = 10,
        dt_myr: float = 1.0,
    ) -> tuple[NDArray, u.Quantity]:
        """
        Assign each system to a time bin by independent inverse-CDF sampling from
        the SFH-shaped target distribution. Mass-INDEPENDENT (no LPT sorting), so
        age and mass are decoupled — matching an unbiased SFH birth-time draw.

        Args:
            primary_array, secondary_array: system mass components (combined as
                primary_array + secondary_array, used here only for per-bin mass
                bookkeeping, NOT for assignment). Must both be the same length.
                Read in Msun unless they carry their own units.
            verbose: print per-bin mass mismatch summary. Default, True
            tolerance: threshold for the mismatch report, interpreted by value:
                None      -> sqrt(target), the expected Poisson scatter
                0 < t < 1 -> that fraction of each bin's target mass
                t >= 1    -> that absolute mass in Msun, same for every bin
                array     -> per-bin absolute mass, length must match n_bins
            rng: numpy Generator for reproducibility. If None, the generator
                belonging to self will be assigned.
            max_reported: how many offending bin indices to list in the report.
            dt_myr: bin width in Myr, always in Myr regardless of time_unit.

        Returns:
            T: bin INDEX per system (array of ints), NOT a time and carrying no
                unit. Bin b spans [b*dt_myr, (b+1)*dt_myr) Myr after Galaxy
                formation; convert with bin_to_T(T, dt_myr) to get birth times
                in this instance's unit and convention.
            total_mass: realized mass per bin, as a Quantity in Msun.
        """
        if rng is None:
            rng = self.rng
        values = (np.asarray(_value(primary_array, U_MASS), dtype=np.float64)
                  + np.asarray(_value(secondary_array, U_MASS),
                               dtype=np.float64))
        system_mass = values.sum()
        # Mass formed per bin, rescaled so the bins sum to this population's
        # total. SFR is Msun/Myr, so dt_myr converts to mass per bin.
        target = np.asarray(
            (self.SFR_Granular(dt_myr).to_value(U_SFR)
             * dt_myr * self._myr_per_unit)
            / (_SFR_TOT_INT[-1] / system_mass),
            dtype=np.float64)

        n = len(values)
        n_bins = len(target)

        tolerance = _value(tolerance, U_MASS)
        if tolerance is None:
            tolerance = target / 100
            margin = f"(1% of target)"
        elif np.isscalar(tolerance):
            if tolerance <= 0:
                raise ValueError(
                    f"tolerance must be positive, got {tolerance}."
                )
            if tolerance < 1:
                margin = f"{tolerance:.2%} of target"
                tolerance = target * float(tolerance)
            else:
                margin = f"{tolerance:g} Msun"
                tolerance = np.full(n_bins, float(tolerance))
        else:
            tolerance = np.asarray(tolerance, dtype=np.float64)
            if tolerance.shape != target.shape:
                raise ValueError(
                    f"tolerance has length {tolerance.size}, expected {n_bins} to "
                    "match the number of time bins."
                )
            margin = "user-supplied per-bin tolerance"

        # Birth-time probability per bin ∝ target (which is ∝ SFR * dt).
        # Only the SHAPE matters here — the mass normalisation in `target`
        # cancels, and survives only in the tolerance report below.
        weights = target / target.sum()
        cdf = np.cumsum(weights)
        cdf[-1] = 1.0                    # guard against float accumulation drift

        # Independent inverse-CDF draw per system — assignment ignores mass.
        # side="right" so zero-weight bins (target[0] is exactly 0) can't be
        # selected: they duplicate the running CDF value of the next bin, and
        # rng.random() can return exactly 0.0.

        u_draw = rng.random(n)
        T = np.searchsorted(cdf, u_draw).astype(np.int64)
        np.clip(T, 0, n_bins - 1, out=T)

        # Per-bin realized mass, vectorized
        bin_sums = np.zeros(n_bins, dtype=np.float64)
        np.add.at(bin_sums, T, values)

        total_mass = [float(bin_sums[b]) for b in range(n_bins)]

        if verbose:
            errors = np.abs(bin_sums - target)
            bad_mask = errors >= tolerance
            if bad_mask.any():
                bad_indices = np.where(bad_mask)[0]
                print(
                    f"Bins exceeding tolerance {margin}: {bad_mask.sum()} "
                    f"(indices: {bad_indices[:max_reported].tolist()}"
                    f"{'...' if len(bad_indices) > max_reported else ''})"
                )
                print(f"That's roughly {(bad_mask.sum() / len(errors)):.1%}.")

        return np.array(T), np.array(total_mass) * U_MASS

    # -- deterministic lookups --------------------------------------------
   
    def _sfr_disc(self, T: np.ndarray, R) -> np.ndarray:
        """Bare disc SFR at forward-time ``T``; assumes T already converted."""
        R = self._as_R(R, T.size)
        out = self._sfr(np.column_stack((T, R)))
        return np.where((R < 0.0) | (R > _R_MAX), 0.0, out)

    def sfr_disc(self, T, R) -> u.Quantity:
        """Disc SFR surface density at (T, R), in Msun per time_unit per kpc^2."""
        return (self._sfr_disc(self._as_T(T), R)
                * U_SFR_SURF).to(self.unit_sfr_surf)

    def _bulge_fraction(self, T: np.ndarray) -> np.ndarray:
        """Bare bulge SFR share at forward-time ``T``; assumes T converted.

        Derived from the interpolated components rather than by interpolating
        the node-wise ratio, so that total_sfr(T) * bulge_fraction(T) recovers
        total_sfr(T, "bulge") exactly. At T = 0 both components vanish; the
        limit is the ratio at the first node, since both rise linearly from
        the origin.
        """
        bulge = np.interp(T, _T_NODES, _SFR_TOT_BULGE)
        total = np.interp(T, _T_NODES, _SFR_TOT)
        return np.divide(bulge, total,
                         out=np.full_like(total, _BULGE_FRAC[1]),
                         where=total > 0.0)

    def bulge_fraction(self, T) -> u.Quantity:
        """Fraction of the total SFR contributed by the bulge at T.

        Dimensionless, so unaffected by the SFR unit convention.
        """
        return (self._bulge_fraction(self._as_T(T))
                * u.dimensionless_unscaled)
     
    def disc_norm(self, T) -> u.Quantity:
        """Azimuthally integrated disc normalisation at T, per time_unit."""
        return (np.interp(self._as_T(T), _T_NODES, _DISC_NORM)
                * U_SFR_LIN).to(self.unit_sfr_lin)

    def total_sfr(self, T, component: str = "total") -> u.Quantity:
        """Total SFR at T for 'total', 'disc' or 'bulge', in Msun per time_unit."""
        table = {"total": _SFR_TOT, "disc": _SFR_TOT_DISC,
                 "bulge": _SFR_TOT_BULGE}
        if component not in table:
            raise ValueError(
                f"component must be one of {sorted(table)}, got {component!r}."
            )
        return (np.interp(self._as_T(T), _T_NODES, table[component])
                * U_SFR).to(self.unit_sfr)
        
    def cumulative_mass(self, T) -> u.Quantity:
        """Stellar mass formed up to T, in Msun.

        A mass rather than a rate, so it is unaffected by the SFR unit
        convention.
        """
        return np.interp(self._as_T(T), _T_NODES, _SFR_TOT_INT) * U_MASS

    def sfr_max(self, T) -> u.Quantity:
        """Envelope of the disc SFR at T, in Msun per time_unit per kpc^2.

        Used as the rejection-sampling ceiling; see ``sampling.RSIGMA_MAX``,
        which is derived from the same table and scales identically.
        """
        return (np.interp(self._as_T(T), _T_NODES, _SFR_MAX)
                * U_SFR_SURF).to(self.unit_sfr_surf)

    # -- convenience -------------------------------------------------------

    def __repr__(self) -> str:
        lo, hi = self.T_range.value
        return (f"{type(self).__name__}(T range=[{lo:g}, {hi:g}] "
                f"{self.time_unit}, R max={_R_MAX:g} kpc, "
                f"clip={self.clip})")