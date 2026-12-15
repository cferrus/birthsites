"""Stochastic position sampling from the SFH-shaped Galactic distribution."""

from __future__ import annotations

from dataclasses import dataclass, field

import astropy.units as u
import numpy as np

from .core import SFHBase, U_LENGTH, _R_MAX, _R_NODES, _SFR_DISC, _T_NODES

U_ANGLE = u.radian   # azimuths, as used internally and by cylindrical views
U_SKY = u.deg        # sky and spherical longitudes/latitudes


def _kpc(value, name: str = "value") -> float:
    """Bare kpc float from a plain number or a length Quantity."""
    if isinstance(value, u.Quantity):
        return float(value.to_value(U_LENGTH))
    return float(value)


def _kpc_array(value, name: str = "value"):
    """Bare 1-D kpc float array from plain numbers or a length Quantity.

    Ravelled, so a Positions is always a flat list of systems however the
    coordinates were shaped on the way in -- the same contract SFHBase applies
    to ``T``, and the one every accessor here documents.
    """
    if isinstance(value, u.Quantity):
        value = value.to_value(U_LENGTH)
    out = np.atleast_1d(np.asarray(value, dtype=np.float64)).ravel()
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values.")
    return out


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
# Each entry fixes the spatial distributions. The SFH itself is shared: only
# where the stars are put differs between conventions. Values carry units so
# the registry documents itself.
MODELS = {
    "nelemans04": {
        "reference": "Nelemans, Yungelson & Portegies Zwart (2004), MNRAS 349, 181",
        "bulge_scale": 0.5 * u.kpc,   # the a in rho ~ exp(-(r/a)^2), spherical
        "hz": 200.0 * u.pc,           # disc p(z) ~ sech^2(z / hz)
    },
    "korol19": {
        "reference": "Korol et al. (2019), MNRAS 483, 5518",
        "bulge_scale": None,
        "hz": None,
    },
}
DEFAULT_MODEL = "nelemans04"

R_SUN = 8.5 * u.kpc          # Galactocentric distance of the Sun
# Sun's position from Nelemans, Yungelson & Portegies Zwart (2001), A&A 375,
# 890, Sect. 4.1. Nelemans et al. (2004) do not give one.
SUN_HEIGHT = -0.03 * u.kpc   # 30 pc below the plane

FRAMES = ("galactocentric", "heliocentric")
SYSTEMS = ("cartesian", "cylindrical", "spherical")

# Rejection envelope for p(R | t) ~ R * Sigma(R, t): the per-node maximum of
# R*Sigma, in Msun/Myr/kpc. Sigma is linear in t between nodes, and the maximum
# of a blend never exceeds the blend of the maxima, so blending the per-node
# maxima in t needs no fudge factor. The maximum at each node is taken on a
# 20001-point grid in R (spacing about 1 pc), which can fall short of the true
# maximum of R*Sigma by up to about 2 parts per million. Kept as bare floats
# because it is compared against bare interpolator output inside the rejection
# loop. Mean acceptance, computed from the table, runs from about 11% in the
# early Galaxy to 49% today.
_R_GRID = np.linspace(0.0, _R_MAX, 20001)
RSIGMA_MAX = np.array([
    (_R_GRID * np.interp(_R_GRID, _R_NODES, _SFR_DISC[i])).max()
    for i in range(_T_NODES.size)
])


def _check_frame(frame: str) -> str:
    if frame not in FRAMES:
        raise ValueError(f"frame must be one of {list(FRAMES)}, got {frame!r}.")
    return frame


def _check_system(system: str) -> str:
    if system not in SYSTEMS:
        raise ValueError(
            f"system must be one of {list(SYSTEMS)}, got {system!r}."
        )
    return system


# ---------------------------------------------------------------------------
# Positions container
# ---------------------------------------------------------------------------

@dataclass
class Positions:
    """Sampled positions, viewable in either frame and any coordinate system.

    Stores galactocentric Cartesian internally; every accessor is a
    deterministic transform of that, so one sample can be read out many ways
    without redrawing. All accessors return ``astropy`` Quantities.

    Frames
    ------
    galactocentric
        Origin at the Galactic centre. The Sun sits at
        ``(0, r_sun, sun_height)``.
    heliocentric
        Origin at the Sun, axes parallel to the galactocentric ones.

    Systems
    -------
    cartesian
        ``(x, y, z)`` in kpc.
    cylindrical
        ``(R, phi, z)``: cylindrical radius in kpc, azimuth in radians
        measured as ``atan2(y, x)``, height in kpc.
    spherical
        Galactocentric: ``(r, lon, lat)`` in kpc and degrees, with
        ``lon = atan2(y, x)``. Heliocentric: ``(d, l, b)``, Galactic
        longitude and latitude as computed in Nelemans et al.'s Galaxy
        model: ``l`` is measured from the direction of the Galactic centre,
        increases toward negative x, and lies in ``(-180, 180]`` degrees;
        ``b`` is positive for points above the Sun (larger z).

        This ``l`` runs opposite to the IAU Galactic longitude. Taking ``z``
        toward the north Galactic pole, the IAU value is ``(-l) % 360``, and
        ``b`` already agrees. The model is symmetric about the line from the
        Sun to the Galactic centre, so both give statistically identical
        skies; convert before comparing with real positions, catalogues or
        ``astropy``.

    Parameters
    ----------
    x, y, z : array_like or Quantity
        Galactocentric Cartesian components. Plain numbers are read as kpc.
    r_sun, sun_height : float or Quantity
        Sun's distance from the Galactic centre and its height z, negative
        below the plane. Plain numbers are read as kpc.
    in_bulge : array_like of bool, optional
        Which systems came from the bulge. Carried alongside the coordinates
        so it can never drift from the positions it describes; see
        :attr:`bulge` and :attr:`disc`.
    """

    x: u.Quantity
    y: u.Quantity
    z: u.Quantity
    r_sun: u.Quantity = field(default=R_SUN)
    sun_height: u.Quantity = field(default=SUN_HEIGHT)
    in_bulge: np.ndarray | None = field(default=None)

    def __post_init__(self):
        # Store bare kpc internally; expose Quantities through the accessors.
        self._x = _kpc_array(self.x, "x")
        self._y = _kpc_array(self.y, "y")
        self._z = _kpc_array(self.z, "z")
        if not (self._x.shape == self._y.shape == self._z.shape):
            raise ValueError(
                f"x, y, z have shapes {self._x.shape}, {self._y.shape}, "
                f"{self._z.shape}; they must match."
            )
        if self.in_bulge is not None:
            self.in_bulge = np.atleast_1d(
                np.asarray(self.in_bulge, dtype=bool)).ravel()
            if self.in_bulge.shape != self._x.shape:
                raise ValueError(
                    f"in_bulge has shape {self.in_bulge.shape}, expected "
                    f"{self._x.shape} to match the coordinates."
                )
        self._r_sun = _kpc(self.r_sun, "r_sun")
        self._sun_height = _kpc(self.sun_height, "sun_height")
        # Re-expose the fields themselves as Quantities.
        self.x = self._x * U_LENGTH
        self.y = self._y * U_LENGTH
        self.z = self._z * U_LENGTH
        self.r_sun = self._r_sun * U_LENGTH
        self.sun_height = self._sun_height * U_LENGTH

    # -- internals ---------------------------------------------------------

    def _xyz(self, frame: str):
        """Bare kpc Cartesian triple in the requested frame."""
        _check_frame(frame)
        if frame == "heliocentric":
            return self._x, self._y - self._r_sun, self._z - self._sun_height
        return self._x, self._y, self._z

    # -- views -------------------------------------------------------------

    def cartesian(self, frame: str = "galactocentric"):
        """``(x, y, z)`` in kpc."""
        x, y, z = self._xyz(frame)
        return x * U_LENGTH, y * U_LENGTH, z * U_LENGTH

    def cylindrical(self, frame: str = "galactocentric"):
        """``(R, phi, z)`` in kpc, radians, kpc."""
        x, y, z = self._xyz(frame)
        return (np.hypot(x, y) * U_LENGTH,
                np.arctan2(y, x) * U_ANGLE,
                z * U_LENGTH)

    def spherical(self, frame: str = "galactocentric"):
        """``(r, lon, lat)`` in kpc and degrees; ``(d, l, b)`` heliocentric."""
        _check_frame(frame)
        x, y, z = self._xyz(frame)
        d_proj = np.hypot(x, y)
        r = np.hypot(d_proj, z)
        if frame == "heliocentric":
            # Galactic convention: l measured from the Galactic centre
            # direction, increasing toward -x.
            lon = np.rad2deg(np.arctan2(-x, -y))
        else:
            lon = np.rad2deg(np.arctan2(y, x))
        lat = np.rad2deg(np.arctan2(z, d_proj))
        return r * U_LENGTH, lon * U_SKY, lat * U_SKY

    def sky(self):
        """``(l, b, distance)`` in degrees, degrees and kpc."""
        d, l, b = self.spherical("heliocentric")
        return l, b, d

    # -- convenience -------------------------------------------------------

    NAMES = {
        ("galactocentric", "cartesian"):   ("x", "y", "z"),
        ("heliocentric", "cartesian"):     ("x", "y", "z"),
        ("galactocentric", "cylindrical"): ("R", "phi", "z"),
        ("heliocentric", "cylindrical"):   ("R", "phi", "z"),
        ("galactocentric", "spherical"):   ("r", "lon", "lat"),
        ("heliocentric", "spherical"):     ("d", "l", "b"),
    }

    def __getitem__(self, key) -> "Positions":
        """Index or slice into a subset, carrying ``in_bulge`` along."""
        return Positions(
            x=self._x[key] * U_LENGTH,
            y=self._y[key] * U_LENGTH,
            z=self._z[key] * U_LENGTH,
            r_sun=self.r_sun, sun_height=self.sun_height,
            in_bulge=(None if self.in_bulge is None else self.in_bulge[key]),
        )

    def _require_mask(self, name: str) -> np.ndarray:
        if self.in_bulge is None:
            raise AttributeError(
                f"{name} needs the bulge/disc mask, which these Positions do "
                "not carry. Build them via PositionSampler.sample_positions, "
                "or pass in_bulge= when constructing them."
            )
        return self.in_bulge

    @property
    def bulge(self) -> "Positions":
        """The bulge systems, as their own :class:`Positions`."""
        return self[self._require_mask("bulge")]

    @property
    def disc(self) -> "Positions":
        """The disc systems, as their own :class:`Positions`."""
        return self[~self._require_mask("disc")]

    @property
    def bulge_fraction(self) -> float:
        """Realized fraction of these systems that came from the bulge."""
        return float(self._require_mask("bulge_fraction").mean())

    @property
    def sun_position(self) -> u.Quantity:
        """Sun's galactocentric ``(x, y, z)`` as a length-3 Quantity in kpc."""
        return np.array([0.0, self._r_sun, self._sun_height]) * U_LENGTH

    def get(self, frame: str = "galactocentric", system: str = "cartesian"):
        """Return the triple for any ``(frame, system)`` pair."""
        _check_frame(frame)
        _check_system(system)
        return getattr(self, system)(frame)

    def as_dict(self, frame: str = "galactocentric",
                system: str = "cartesian") -> dict:
        """Same as :meth:`get`, keyed by the component names for that view."""
        return dict(zip(self.NAMES[(frame, system)], self.get(frame, system)))

    def __len__(self) -> int:
        return self._x.size

    def __repr__(self) -> str:
        split = ("" if self.in_bulge is None
                 else f", {int(self.in_bulge.sum())} bulge / "
                      f"{int((~self.in_bulge).sum())} disc")
        return f"Positions({len(self)} systems, galactocentric kpc{split})"


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------

class PositionSampler(SFHBase):
    """Draw Galactic positions for systems born at time ``T``.

    Every sampling method takes a scalar or array-like ``T`` and returns
    ``len(T)`` positions as Quantities. Systems are assigned to the bulge or
    the disc in proportion to their SFR contribution at ``T``; ``T`` follows
    the unit and range conventions of :class:`SFHBase`.

    **Nelemans et al. (2004), the default.** The bulge is spherical with
    density ``rho(r) ~ exp(-(r/a)^2)``, ``a = 0.5`` kpc. The disc has a
    separable ``sech^2(z / hz)`` vertical profile with ``hz = 200`` pc, uniform
    azimuth, and a radial distribution whose CDF is the SFR-weighted annular
    integral

        P(R, t) = int_0^R SFR(R', t) 2 pi R' dR'
                  / int_0^Rmax SFR(R', t) 2 pi R' dR',

    i.e. ``p(R | t) ~ R * SFR(R, t)``, drawn here by rejection sampling. The
    constant ``2 pi`` cancels in the normalisation.

    **Supplying your own components.** :meth:`sample_positions` accepts ``R``,
    ``phi``, ``z`` and ``in_bulge``; anything left as ``None`` is drawn. These
    are galactocentric cylindrical, which is the model's natural
    parametrisation: the disc factorises into ``p(R|T) p(phi) p(z)``, and the
    isotropic bulge factorises the same way (Rayleigh R, uniform phi, normal
    z). Because the three are independent, fixing any subset and drawing the
    rest is exact rather than an override that distorts the distribution.

    ``z`` may also be given heliocentric via ``z_frame="heliocentric"``, since
    that is a constant shift along the same axis. ``R`` and ``phi`` cannot:
    heliocentric ``R`` and ``phi`` each mix the galactocentric ``R`` and
    ``phi``, so conditioning on one would need a joint draw the model does not
    factorise into.

    Parameters
    ----------
    model : str, default "nelemans04"
        Which spatial convention to use. See ``MODELS``.
    bulge_scale : float or Quantity, optional
        The ``a`` in ``rho(r) ~ exp(-(r/a)^2)``. This is NOT the Gaussian
        sigma; see :attr:`bulge_sigma`. Plain numbers are read as kpc.
        Defaults to the model's value.
    hz : float or Quantity, optional
        Disc scale height. Plain numbers are read as kpc, so pass
        ``200 * u.pc`` or ``0.2``. Defaults to the model's value.
    r_sun, sun_height : float or Quantity
        Sun's distance from the Galactic centre and its height z, negative
        below the plane. Plain numbers are read as kpc. Defaults to 8.5 kpc
        and -30 pc, as in Nelemans, Yungelson & Portegies Zwart (2001),
        A&A 375, 890.
    max_tries : int
        Safety cap on rejection-sampling rounds.
    """

    def __init__(self, model: str = DEFAULT_MODEL, bulge_scale=None, hz=None,
                 r_sun=R_SUN, sun_height=SUN_HEIGHT,
                 max_tries: int = 1000, **kwargs):
        super().__init__(**kwargs)
        if model not in MODELS:
            raise ValueError(
                f"Unknown model {model!r}; choose from {sorted(MODELS)}."
            )
        spec = MODELS[model]
        if spec["bulge_scale"] is None and (bulge_scale is None or hz is None):
            raise NotImplementedError(
                f"The {model!r} spatial model ({spec['reference']}) is not "
                "implemented yet; pass bulge_scale and hz explicitly, or use "
                f"model={DEFAULT_MODEL!r}."
            )
        self.model = model
        # Bare kpc internally; the properties below expose Quantities.
        self._bulge_scale = _kpc(
            spec["bulge_scale"] if bulge_scale is None else bulge_scale,
            "bulge_scale")
        self._hz = _kpc(spec["hz"] if hz is None else hz, "hz")
        self._r_sun = _kpc(r_sun, "r_sun")
        self._sun_height = _kpc(sun_height, "sun_height")
        if self._bulge_scale <= 0.0 or self._hz <= 0.0:
            raise ValueError("bulge_scale and hz must be positive.")
        self.max_tries = int(max_tries)

    # -- configuration, as Quantities --------------------------------------

    @property
    def reference(self) -> str:
        """Literature reference for the active spatial model."""
        return MODELS[self.model]["reference"]

    @property
    def bulge_scale(self) -> u.Quantity:
        """The ``a`` in ``rho(r) ~ exp(-(r/a)^2)``, in kpc."""
        return self._bulge_scale * U_LENGTH

    @property
    def bulge_sigma(self) -> u.Quantity:
        """Per-axis Gaussian sigma in kpc, derived from ``bulge_scale``.

        ``rho(r) ~ exp(-(r/a)^2)`` is an isotropic Gaussian whose per-axis
        standard deviation is ``a / sqrt(2)``, since the joint density of three
        independent ``N(0, sigma)`` draws is ``exp(-r^2 / 2 sigma^2)``. Setting
        sigma to ``a`` directly would give a bulge sqrt(2) times too large.
        """
        return self._bulge_sigma * U_LENGTH

    @property
    def _bulge_sigma(self) -> float:
        """Bare kpc per-axis sigma, for the RNG calls."""
        return self._bulge_scale / np.sqrt(2.0)

    @property
    def hz(self) -> u.Quantity:
        """Disc scale height in kpc."""
        return self._hz * U_LENGTH

    @property
    def r_sun(self) -> u.Quantity:
        """Sun's Galactocentric radius in kpc."""
        return self._r_sun * U_LENGTH

    @property
    def sun_height(self) -> u.Quantity:
        """Sun's height above the Galactic plane in kpc."""
        return self._sun_height * U_LENGTH

    @property
    def r_max(self) -> u.Quantity:
        """Outer edge of the tabulated disc in kpc."""
        return _R_MAX * U_LENGTH

    # -- component assignment ---------------------------------------------

    def _in_bulge(self, T: np.ndarray) -> np.ndarray:
        """Bulge mask at forward-time ``T``; assumes T already converted."""
        return self.rng.random(T.size) < self._bulge_fraction(T)

    def in_bulge(self, T) -> np.ndarray:
        """Boolean mask: True where the system is drawn from the bulge.

        A mask, so it carries no unit.

        This is an INDEPENDENT draw from the one :meth:`sample_positions`
        makes internally, so the two will not agree. To split a sampled
        population, use the mask that travels with the result instead::

            pos = sampler.sample_positions(T)
            pos.bulge.cartesian()      # not pos.cartesian()[0][sampler.in_bulge(T)]

        Use this method when you want the mask on its own, for instance to
        fix the split across several draws by passing it back in as
        ``in_bulge=``.
        """
        return self._in_bulge(self._as_T(T))

    # -- individual components --------------------------------------------

    def _sample_radius(self, T: np.ndarray) -> np.ndarray:
        """Bare kpc disc radii at forward-time ``T``; assumes T converted."""
        env = np.interp(T, _T_NODES, RSIGMA_MAX)
        if np.any(env <= 0.0):
            raise ValueError(
                "No disc star formation at the requested T (envelope is "
                "zero). The Galaxy-formation end of the range has no sources "
                "to draw from; check the unit and range of T."
            )

        R = np.empty(T.size, dtype=np.float64)
        todo = np.arange(T.size)
        for _ in range(self.max_tries):
            if todo.size == 0:
                break
            R_try = self.rng.uniform(0.0, _R_MAX, todo.size)
            y_try = self.rng.uniform(0.0, 1.0, todo.size) * env[todo]
            sigma = self._sfr(np.column_stack((T[todo], R_try)))
            keep = y_try <= R_try * sigma
            R[todo[keep]] = R_try[keep]
            todo = todo[~keep]
        # Tested after the loop, not at the top of the next round: a draw that
        # finishes on the final allowed round has nothing left to do and must
        # not be reported as a failure.
        if todo.size:
            raise RuntimeError(
                f"Rejection sampling failed to converge for {todo.size} "
                f"systems in {self.max_tries} rounds."
            )
        return R

    def sample_radius(self, T) -> u.Quantity:
        """Draw disc R in kpc from p(R | T) ~ R * SFR(R, T) by rejection.

        Mean acceptance runs from about 11% in the early Galaxy to 49% today,
        so this draws about 2 to 9 times ``len(T)`` candidates. It is the most
        expensive part of a large population draw; supplying ``R`` to
        :meth:`sample_positions` skips it entirely.
        """
        return self._sample_radius(self._as_T(T)) * U_LENGTH

    def _sample_height(self, n: int) -> np.ndarray:
        """Bare kpc heights from a sech^2(z / hz) profile via inverse CDF.

        The full symmetric CDF is ``F(z) = (1 + tanh(z / hz)) / 2``, so
        ``z = hz * arctanh(2u - 1)``. Sign falls out of the draw rather than
        being applied afterwards. The clip guards ``arctanh(+-1) = +-inf``,
        which ``uniform`` can reach at its low end; it caps ``|z|`` at 17.6
        scale heights. Each tail beyond that holds about 5e-16 of the mass.
        """
        u_draw = self.rng.uniform(-1.0, 1.0, n)
        np.clip(u_draw, -1.0 + 1e-15, 1.0 - 1e-15, out=u_draw)
        return self._hz * np.arctanh(u_draw)

    def sample_height(self, n: int) -> u.Quantity:
        """Draw ``n`` disc heights in kpc from a sech^2(z / hz) profile.

        Takes a COUNT, not ``T``, unlike most of this class: the vertical
        profile has no time dependence in this model.
        """
        return self._sample_height(n) * U_LENGTH

    def sample_azimuth(self, n: int) -> u.Quantity:
        """Draw ``n`` azimuths uniformly on [0, 2*pi), in radians.

        Takes a COUNT, not ``T``; the azimuth distribution is
        time-independent.
        """
        return self.rng.uniform(0.0, 2.0 * np.pi, n) * U_ANGLE

    # -- the full draw -----------------------------------------------------

    @staticmethod
    def _given(value, n: int, unit, name: str):
        """Coerce a supplied component to a bare length-n array in ``unit``."""
        if value is None:
            return None
        if isinstance(value, u.Quantity):
            value = value.to_value(unit)
        value = np.atleast_1d(np.asarray(value, dtype=np.float64)).ravel()
        if value.size == 1:
            value = np.repeat(value, n)
        elif value.size != n:
            raise ValueError(
                f"{name} has length {value.size}, expected 1 or {n} to match T."
            )
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} contains non-finite values.")
        return value

    def sample_positions(self, T, R=None, phi=None, z=None, in_bulge=None,
                         z_frame: str = "galactocentric") -> Positions:
        """Draw positions, optionally fixing some galactocentric components.

        Parameters
        ----------
        T : scalar or array_like
            Birth times, in this instance's unit or as a Quantity.
        R : array_like or Quantity, optional
            Galactocentric cylindrical radius. Plain numbers are read as kpc.
            Drawn if omitted.
        phi : array_like or Quantity, optional
            Galactocentric azimuth ``atan2(y, x)``. Plain numbers are read as
            RADIANS; a bare array of degrees is silently misread, so wrap it as
            ``my_phi * u.deg`` and the conversion is handled. Drawn if
            omitted.
        z : array_like or Quantity, optional
            Height, in ``z_frame``. Plain numbers are read as kpc. Drawn if
            omitted.
        in_bulge : array_like of bool, optional
            Which systems belong to the bulge. Drawn from the SFH if omitted.
        z_frame : {"galactocentric", "heliocentric"}
            Frame of a supplied ``z``. Heliocentric is accepted because it is
            a constant shift along the same axis.

        Returns
        -------
        Positions
            Read out with ``.cartesian(frame)``, ``.cylindrical(frame)``,
            ``.spherical(frame)``, ``.sky()`` or ``.as_dict(frame, system)``.
            Every accessor returns Quantities. The bulge/disc mask used for
            this draw travels with the result: ``.bulge`` and ``.disc`` give
            the two subsets, and ``.in_bulge`` the raw mask.

        Notes
        -----
        Supplied components must be galactocentric, since ``(R, phi, z)`` is
        the parametrisation in which this model factorises. Heliocentric ``R``
        or ``phi`` each mix the galactocentric ``R`` and ``phi``, so they
        cannot be used; convert to galactocentric first.
        """
        _check_frame(z_frame)
        T = self._as_T(T)
        n = T.size

        R = self._given(R, n, U_LENGTH, "R")
        phi = self._given(phi, n, U_ANGLE, "phi")
        z = self._given(z, n, U_LENGTH, "z")
        if z is not None and z_frame == "heliocentric":
            z = z + self._sun_height

        if R is not None:
            if np.any(R < 0.0):
                raise ValueError("R must be non-negative.")
            if np.any(R > _R_MAX):
                raise ValueError(
                    f"R reaches {R.max():g} kpc, beyond the tabulated disc "
                    f"edge at {_R_MAX:g} kpc. The star formation history is "
                    "not defined out there, so a system placed there has no "
                    "model behind it."
                )

        if in_bulge is None:
            bulge = self._in_bulge(T)
        else:
            bulge = np.atleast_1d(np.asarray(in_bulge, dtype=bool)).ravel()
            if bulge.size == 1:
                bulge = np.repeat(bulge, n)
            elif bulge.size != n:
                raise ValueError(
                    f"in_bulge has length {bulge.size}, expected 1 or {n}."
                )

        out_R = np.empty(n)
        out_z = np.empty(n)

        # The bulge in cylindrical coordinates: three independent N(0, sigma)
        # draws give Rayleigh(sigma) in R and N(0, sigma) in z, with uniform
        # phi. Identical to sampling xyz directly, but keeps every component
        # separately overridable.
        n_bulge = int(bulge.sum())
        if n_bulge:
            out_R[bulge] = (R[bulge] if R is not None
                            else self.rng.rayleigh(self._bulge_sigma, n_bulge))
            out_z[bulge] = (z[bulge] if z is not None
                            else self.rng.normal(0.0, self._bulge_sigma,
                                                 n_bulge))

        disc = ~bulge
        n_disc = int(disc.sum())
        if n_disc:
            out_R[disc] = (R[disc] if R is not None
                           else self._sample_radius(T[disc]))
            out_z[disc] = (z[disc] if z is not None
                           else self._sample_height(n_disc))

        out_phi = (phi if phi is not None
                   else self.rng.uniform(0.0, 2.0 * np.pi, n))

        return Positions(
            x=out_R * np.cos(out_phi) * U_LENGTH,
            y=out_R * np.sin(out_phi) * U_LENGTH,
            z=out_z * U_LENGTH,
            r_sun=self.r_sun, sun_height=self.sun_height,
            in_bulge=bulge,
        )

    # -- thin wrappers -----------------------------------------------------

    def sample_xyz(self, T, **kwargs):
        """Galactocentric Cartesian coordinates in kpc, each of ``len(T)``."""
        return self.sample_positions(T, **kwargs).cartesian("galactocentric")

    def sample_galactic(self, T, **kwargs):
        """Heliocentric ``(l, b, distance)`` in degrees, degrees and kpc."""
        return self.sample_positions(T, **kwargs).sky()

    # -- frame conversion --------------------------------------------------

    def to_galactic(self, x, y, z):
        """Convert galactocentric ``(x, y, z)`` to ``(l, b, dist)``.

        Accepts plain kpc values or Quantities; returns degrees, degrees and
        kpc. Equivalent to building a :class:`Positions` and calling
        :meth:`Positions.sky`.
        """
        return Positions(x=x, y=y, z=z, r_sun=self.r_sun,
                         sun_height=self.sun_height).sky()