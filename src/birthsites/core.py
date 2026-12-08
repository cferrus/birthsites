"""Base class: T normalisation and deterministic SFH lookups."""

from __future__ import annotations

import astropy.units as u
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import RegularGridInterpolator

from .data import (
    BULGE_FRAC, DISC_INTEGRAL, R_MAX, SFR_R_disc, SFR_disc, SFR_max, SFR_t,
    SFR_tot, SFR_tot_bulge, SFR_tot_disc, T_MAX, T_MIN, T_PRESENT,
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
U_DISC_NORM = u.Msun * u.kpc / u.Myr        # disc volume normalisation

# Vertical scale height assumed by :meth:`SFHBase.disc_norm` when the instance
# has none of its own. PositionSampler carries a real ``hz`` and overrides it.
DEFAULT_HZ = 0.2 * u.kpc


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
_SFR_MAX = np.asarray(_value(SFR_max, U_SFR_LIN), dtype=np.float64)
_DISC_INTEGRAL = np.asarray(_value(DISC_INTEGRAL, U_SFR), dtype=np.float64)
_BULGE_FRAC = np.asarray(_value(BULGE_FRAC, u.dimensionless_unscaled),
                         dtype=np.float64)

_T_MIN = float(_value(T_MIN, U_TIME))
_T_MAX = float(_value(T_MAX, U_TIME))
_T_PRESENT = float(_value(T_PRESENT, U_TIME))
_R_MAX = float(_value(R_MAX, U_LENGTH))

# Mass formed up to each table node: the exact integral of the piecewise-linear
# total SFR that total_sfr interpolates. Matches the tabulated SFR_tot_int to
# its four significant figures.
_MASS_AT_NODES = np.concatenate((
    [0.0],
    np.cumsum(np.diff(_T_NODES) * 0.5 * (_SFR_TOT[1:] + _SFR_TOT[:-1])),
))


def _mass_formed(T) -> np.ndarray:
    """Bare Msun formed from Galaxy formation up to bare-Myr ``T``.

    Exact for the piecewise-linear SFR: the mass up to the node below ``T``,
    plus a trapezoid from that node to ``T``, which is exact because the SFR
    is linear in between. Consistent with :meth:`SFHBase.total_sfr` by
    construction, unlike interpolating a table of cumulative masses.
    """
    T = np.clip(np.asarray(T, dtype=np.float64), _T_MIN, _T_MAX)
    k = np.clip(np.searchsorted(_T_NODES, T, side="right") - 1,
                0, _T_NODES.size - 2)
    sfr_T = np.interp(T, _T_NODES, _SFR_TOT)
    return _MASS_AT_NODES[k] + (T - _T_NODES[k]) * 0.5 * (_SFR_TOT[k] + sfr_T)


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


def _counts_largest_remainder(weights: np.ndarray, n: int) -> np.ndarray:
    """Integer per-bin counts summing to ``n``, closest to ``n * weights``.

    Floor everything, then hand the leftover systems to the bins with the
    largest fractional parts. Exact by construction, so the realised birth-time
    histogram reproduces the SFH shape instead of scattering around it.
    """
    exact = weights * n
    counts = np.floor(exact).astype(np.int64)
    short = int(n - counts.sum())
    if short:
        counts[np.argsort(-(exact - counts))[:short]] += 1
    return counts


ASSIGNMENT_METHODS = ("random", "stratified", "mass_balanced")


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
        Source of all random draws. Defaults to ``np.random.default_rng(725)``,
        so results repeat from run to run and two default objects give
        identical draws. Pass ``np.random.default_rng()`` for new draws each
        run, or share one generator with a wider pipeline.
    clip : bool, default True
        Clip out-of-range T to the grid edges instead of raising.
    t_present : float or Quantity, optional
        Age of the Galaxy, read in ``time_unit`` unless it carries its own
        unit. Used only as the pivot for age conversions (:meth:`age_at`,
        :meth:`T_from_age`); birth-time binning always covers the whole
        tabulated history. Defaults to 13583 Myr converted into
        ``time_unit``.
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

    @property
    def unit_disc_norm(self) -> u.UnitBase:
        """Astropy unit for the disc volume normalisation."""
        return U_MASS * U_LENGTH / self.unit_time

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

    def _bin_grid(self, dt) -> tuple[float, int]:
        """Bin width in Myr and number of bins for ``dt`` in ``time_unit``.

        The bins tile the tabulated history, Galaxy formation to the present
        day, exactly: a ``dt`` that does not divide it evenly is nudged to the
        nearest width that does. Every method that bins the history goes
        through here, so they all agree on where the bins are.
        """
        step = float(_value(dt, u.Unit(self.time_unit))) * self._myr_per_unit
        if not np.isfinite(step) or step <= 0.0:
            raise ValueError(f"dt must be positive and finite, got {dt!r}.")
        span = _T_MAX - _T_MIN
        n_bins = int(round(span / step))
        if n_bins < 1:
            raise ValueError(
                f"dt = {dt!r} is longer than the whole history "
                f"({span / self._myr_per_unit:g} {self.time_unit})."
            )
        return span / n_bins, n_bins

    def SFR_Granular(self, dt=1.0) -> u.Quantity:
        """SFR at the edges of evenly spaced bins covering the whole history.

        ``dt`` is a bin width in this instance's ``time_unit``. The bins run
        from Galaxy formation to the present day; if ``dt`` does not divide
        that evenly, the width is nudged to the nearest one that does. Returns
        the SFR in Msun per ``time_unit`` at the ``n_bins + 1`` bin edges.

        These are point values of a rate. To weight bins by the mass formed in
        them, use :meth:`bin_masses`, which integrates the SFR across each bin.
        """
        _, n_bins = self._bin_grid(dt)
        edges = np.linspace(_T_MIN, _T_MAX, n_bins + 1)
        return (np.interp(edges, _T_NODES, _SFR_TOT) * U_SFR).to(self.unit_sfr)

    def bin_masses(self, dt=1.0) -> u.Quantity:
        """Stellar mass formed in each bin of width ``dt``, in Msun.

        Bin ``b`` spans ``[b * step, (b + 1) * step)`` after Galaxy formation,
        where ``step`` is ``dt`` nudged to tile the history (see
        :meth:`SFR_Granular`). Each value is the exact integral of the total
        SFR across its bin, so the bins sum to ``cumulative_mass`` at the
        present day.
        """
        _, n_bins = self._bin_grid(dt)
        edges = np.linspace(_T_MIN, _T_MAX, n_bins + 1)
        return np.diff(_mass_formed(edges)) * U_MASS

    def bin_to_T(self, bin_idx, dt=1.0) -> u.Quantity:
        """Birth time at the middle of each bin, in this instance's unit.

        Pass the same ``dt`` used for the draw, in ``time_unit`` or as a
        Quantity. Bin ``b`` spans ``[b * step, (b + 1) * step)``, so this
        returns ``(b + 0.5) * step``. Using the midpoint rather than an edge
        avoids shifting every birth time by half a bin.
        """
        step, n_bins = self._bin_grid(dt)
        idx = np.asarray(bin_idx, dtype=np.float64)
        if np.any(idx < 0) or np.any(idx > n_bins - 1):
            raise ValueError(
                f"bin indices must lie in [0, {n_bins - 1}] for this dt."
            )
        return self._to_user(_T_MIN + (idx + 0.5) * step)

    def adaptive_grouping_sfh_sampling(
        self,
        primary_array: ArrayLike,
        secondary_array: ArrayLike,
        verbose: bool = True,
        tolerance: ArrayLike | float | None = None,
        rng: np.random.Generator | None = None,
        max_reported: int = 10,
        dt_myr: float = 1.0,
        method: str = "mass_balanced",
    ) -> tuple[NDArray, u.Quantity]:
        """
        Assign each system to a birth-time bin, so that the population's mass
        is spread over the history in proportion to the mass the SFH forms in
        each bin. No method correlates a system's mass with its birth time;
        see ``method`` for how they differ.

        Args:
            primary_array, secondary_array: system mass components (combined as
                primary_array + secondary_array, used here only for per-bin mass
                bookkeeping, NOT for assignment). Must both be the same length.
                Read in Msun unless they carry their own units.
            verbose: print per-bin mass mismatch summary. Default, True
            tolerance: threshold for the mismatch report, interpreted by value:
                None      -> 1% of each bin's target mass
                0 < t < 1 -> that fraction of each bin's target mass
                t >= 1    -> that absolute mass in Msun, same for every bin
                array     -> per-bin absolute mass, length must match n_bins
		Quantity  -> a Quantity is always an absolute mass, may it be 
				scalar or per bin. 
            rng: numpy Generator for reproducibility. If None, the object's
                own ``rng`` is used, which is seeded with 725 by default.
            max_reported: how many offending bin indices to list in the report.
            dt_myr: bin width, in Myr regardless of time_unit. A Quantity is
                honoured as given. Nudged so the bins tile the history
                exactly; see bin_masses.
            method: how systems are assigned to bins. All three are
                mass-unbiased -- none of them correlates mass with birth time
                -- and they differ only in how much sampling scatter is left
                in the per-bin mass:
                'mass_balanced' -> exact per-bin counts by largest remainder,
                    and each bin's members spread evenly through the mass
                    ranking with a random phase. Every bin sees the
                    population's own mass distribution, so both the occupancy
                    fluctuation and the membership lottery go. The default:
                    most accurate at every population size, by ~90x at 5e7
                    systems. Costs an extra sort -- about 3x the time and 1.7x
                    the peak memory of 'random', which is 15 s and 3.6 GB at
                    5e7 systems.
                'stratified'    -> exact per-bin counts, membership by uniform
                    shuffle. Removes the occupancy fluctuation only; roughly
                    2-3x less per-bin mass error than 'random', and the
                    cheapest of the three.
                'random'        -> independent inverse-CDF draw per system.
                    Bin occupancies fluctuate multinomially, so per-bin mass
                    scatters as 1/sqrt(systems per bin). Use it when you want a
                    genuine stochastic realisation of the SFH rather than a
                    representation of it.

                The floor on all of them is discreteness: with fewer systems
                than bins no assignment can match a bin target closely, since
                one system is already larger than the target.

        Returns:
            T: bin INDEX per system (array of ints), NOT a time and carrying no
                unit. Bin b spans [b*step, (b+1)*step) Myr after Galaxy
                formation, where step is dt_myr nudged to tile the history.
                Convert with bin_to_T(T, dt_myr * u.Myr) to get each bin's
                midpoint birth time in this instance's unit. Pass the
                Quantity, since bin_to_T reads a plain number in time_unit.
            total_mass: realized mass per bin, as a Quantity in Msun.
        """
        if method not in ASSIGNMENT_METHODS:
            raise ValueError(
                f"method must be one of {list(ASSIGNMENT_METHODS)}, "
                f"got {method!r}."
            )
        if rng is None:
            rng = self.rng
        primary = np.atleast_1d(np.asarray(
            _value(primary_array, U_MASS), dtype=np.float64)).ravel()
        secondary = np.atleast_1d(np.asarray(
            _value(secondary_array, U_MASS), dtype=np.float64)).ravel()
        if primary.size != secondary.size:
            raise ValueError(
                f"primary_array and secondary_array have lengths "
                f"{primary.size} and {secondary.size}; they must match."
            )
        if primary.size == 0:
            raise ValueError("primary_array and secondary_array are empty.")
        if not (np.all(np.isfinite(primary)) and np.all(np.isfinite(secondary))):
            raise ValueError("System masses contain non-finite values.")
        # Checked per component, not on the sum: a negative component is
        # unphysical even where it cancels against its partner.
        if np.any(primary < 0.0) or np.any(secondary < 0.0):
            raise ValueError("System masses must be non-negative.")
        values = primary + secondary
        system_mass = values.sum()
        if system_mass <= 0.0:
            raise ValueError(
                "Total system mass is zero; there is nothing to distribute "
                "over the star formation history."
            )

        # dt_myr is in Myr by definition, but bin_masses reads its argument in
        # time_unit, so convert before handing it over. Without this a Gyr
        # instance would silently bin the history by Gyr instead of Myr.
        step_myr = float(_value(dt_myr, U_TIME))
        if not np.isfinite(step_myr) or step_myr <= 0.0:
            raise ValueError(f"dt_myr must be positive, got {dt_myr!r}.")
        # Mass formed in each bin, rescaled so the bins sum to this
        # population's total.
        formed = self.bin_masses(step_myr / self._myr_per_unit).to_value(U_MASS)
        target = formed * (system_mass / formed.sum())

        n = len(values)
        n_bins = len(target)
        if tolerance is None:
            tolerance = target/ 100
            margin = "1% of target"
        elif isinstance(tolerance, u.Quantity):
            tolerance = _value(tolerance, U_MASS)
            if np.isscalar(tolerance):
                if tolerance <= 0:
                    raise ValueError(
                        f"tolerance must be positive, got {tolerance}."
                    )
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
        else:
            if np.isscalar(tolerance):
                if tolerance <= 0:
                    raise ValueError(
                        f"tolerance must be positive, got {tolerance}."
                    )
                elif tolerance < 1:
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

        if method == "random":
            cdf = np.cumsum(weights)
            cdf[-1] = 1.0                # guard against float accumulation drift
            # Independent inverse-CDF draw per system — ignores mass.
            u_draw = rng.random(n)
            T = np.searchsorted(cdf, u_draw).astype(np.int64)
            np.clip(T, 0, n_bins - 1, out=T)
        else:
            counts = _counts_largest_remainder(weights, n)
            labels = np.repeat(np.arange(n_bins), counts)
            if method == "stratified":
                # Exact per-bin counts, membership by uniform shuffle. Which
                # system lands where stays independent of its mass.
                T = labels
                rng.shuffle(T)
            else:                        # "mass_balanced"
                # Exact per-bin counts, and each bin's members are spread
                # evenly through the mass ranking with a random phase per bin.
                # Every bin therefore sees the population's own mass
                # distribution, which removes the membership lottery WITHOUT
                # tying mass to birth time: a bin's expected mass rank is the
                # population median whatever the bin.
                starts = np.cumsum(counts) - counts
                within = np.arange(n, dtype=np.int64) - starts[labels]
                phase = rng.random(n_bins)
                keys = (within + phase[labels]) / counts[labels]
                seq = labels[np.argsort(keys, kind="stable")]
                T = np.empty(n, dtype=np.int64)
                T[np.argsort(values, kind="stable")] = seq

        # Per-bin realized mass, vectorized
        bin_sums = np.zeros(n_bins, dtype=np.float64)
        np.add.at(bin_sums, T, values)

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

        return T, bin_sums * U_MASS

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
     
    def disc_norm(self, T, hz=None) -> u.Quantity:
        """Disc volume normalisation at T, in Msun kpc per time_unit.

        ``int R Sigma(R, T) sech^2(z / hz) dR dz``, which is
        ``2 * hz * int R Sigma dR`` since ``int sech^2(z / hz) dz = 2 hz``.
        This is the denominator that turns ``Sigma(R, T) sech^2(z / hz)`` into
        a normalised three-dimensional disc density.

        It therefore scales linearly with the scale height. ``hz`` defaults to
        this instance's own -- :attr:`PositionSampler.hz` -- and to
        ``DEFAULT_HZ`` for a plain :class:`SFHBase`, which carries no geometry.
        Pass ``hz=`` to override; plain numbers are read as kpc.
        """
        if hz is None:
            hz = getattr(self, "hz", DEFAULT_HZ)
        hz_kpc = float(_value(hz, U_LENGTH))
        if not np.isfinite(hz_kpc) or hz_kpc <= 0.0:
            raise ValueError(f"hz must be positive, got {hz!r}.")
        integral = np.interp(self._as_T(T), _T_NODES, _DISC_INTEGRAL)
        return (2.0 * hz_kpc * integral * U_DISC_NORM).to(self.unit_disc_norm)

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

        The exact integral of :meth:`total_sfr` from Galaxy formation to
        ``T``. A mass rather than a rate, so it is unaffected by the SFR unit
        convention.
        """
        return _mass_formed(self._as_T(T)) * U_MASS

    def sfr_max(self, T) -> u.Quantity:
        """Rejection envelope at T, in Msun per time_unit per kpc.

        The tabulated maximum of ``R * Sigma`` over radius, so it is radially
        integrated -- per kpc, not per kpc^2. ``sampling.RSIGMA_MAX`` is the
        same quantity recomputed from ``SFR_disc`` on a fine grid; that one is
        what the sampler actually uses, and the two agree to the precision of
        the tabulated values.
        """
        return (np.interp(self._as_T(T), _T_NODES, _SFR_MAX)
                * U_SFR_LIN).to(self.unit_sfr_lin)

    # -- convenience -------------------------------------------------------

    def __repr__(self) -> str:
        lo, hi = self.T_range.value
        return (f"{type(self).__name__}(T range=[{lo:g}, {hi:g}] "
                f"{self.time_unit}, R max={_R_MAX:g} kpc, "
                f"clip={self.clip})")
