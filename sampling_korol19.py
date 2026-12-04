"""Stochastic position sampling from the SFH-shaped Galactic distribution.

DUPLICATE OF ``sampling.py`` -- implements the Korol et al. (2019) spatial
model. Every departure from ``sampling.py`` sits between a matched pair of

    # >>> KOROL19 EDIT n: what changed >>>
    ...
    # <<< END KOROL19 EDIT n <<<

so ``diff sampling.py sampling_korol19.py`` shows nothing outside those blocks
except this docstring, which is edit 1. The default model is still
``nelemans04``, and a ``nelemans04`` sampler built from this module is
bit-identical to one built from ``sampling.py`` -- same positions from the
same seed; the edits only add the machinery ``korol19`` needs.

Edits
-----
1. This header.
2. Extra imports for the Korol disc normalisation.
3. ``MODELS``: ``korol19`` filled in, plus the new keys both models now carry.
4. Module-level Korol constants and the truncated-exponential radial helpers.
5. ``PositionSampler`` class docstring: the Korol model described.
6. ``__init__``: resolve the new parameters; drop the ``NotImplementedError``.
7. New configuration properties (``disc_scale``, ``bulge_r_max``, masses).
8. ``_bulge_sigma``: the two papers mean different things by "0.5 kpc".
9. ``_bulge_fraction``: fixed mass-ratio split as an alternative to the SFH.
10. ``_sample_radius``: fixed exponential disc instead of rejection sampling.
11. ``_sfr_disc`` and ``disc_norm``: overridden so the Korol disc is described
    by the same accessors ``plot.py`` already calls.

The Korol et al. (2019) model
-----------------------------
Korol, Rossi & Barausse (2019), MNRAS 483, 5518, "A multimessenger study of
the Milky Way's stellar disc and bulge with LISA, Gaia, and LSST"
(arXiv:1806.03306). Their equations 1 and 2, with Table 1 parameters:

    rho_disc(t, R, z) = rho_BP(t) exp(-R / R_d) sech^2(z / Z_d)
    rho_bulge(r)      = M_b / (sqrt(2 pi) r_b)^3 exp(-r^2 / (2 r_b^2))

    R_d = 2.5 kpc     Z_d = 0.3 kpc    R_d,max = 19 kpc    M_d = 5.0e10 Msun
    r_b = 0.5 kpc                      r_b,max = 3 kpc     M_b = 2.6e10 Msun

Three things differ from ``nelemans04``, and all three matter:

**The bulge is sqrt(2) wider despite both papers writing "0.5 kpc".** Nelemans
has ``rho ~ exp(-(r/a)^2)`` with ``a = 0.5``, i.e. per-axis sigma
``a / sqrt(2) = 0.354`` kpc. Korol has ``rho ~ exp(-r^2 / (2 r_b^2))`` with
``r_b = 0.5``, i.e. per-axis sigma ``r_b = 0.5`` kpc exactly. Reading Korol's
number through Nelemans' convention shrinks the bulge by 29 per cent.

**The disc radial profile is fixed, not SFH-shaped.** ``rho_BP(t)`` is the
plane-projected Boissier & Prantzos (1999) star formation rate -- a function
of time ALONE. The radial shape is the fixed exponential ``exp(-R / R_d)``,
so ``p(R)`` is the same at every epoch. In ``nelemans04`` the radial shape
comes from the tabulated ``Sigma(R, t)`` and migrates outward as the disc
grows. Korol's ``R_d,max = 19`` kpc happens to coincide with the tabulated
disc edge ``_R_MAX``, so the existing range checks already enforce it.

**The bulge/disc split can be a fixed mass ratio.** Table 1's masses give
``M_b / (M_b + M_d) = 0.342``, flat in time. The SFH tables instead give a
split that falls from 0.478 in the early Galaxy to 0.093 today (0.284
integrated over the full history). These are different statements -- Table 1
parametrises the present-day potential, the SFH tables parametrise where stars
were born -- so ``bulge_fraction=`` selects between them explicitly rather
than one being silently assumed.

Not implemented: the bulge truncation at ``r_b,max = 3`` kpc. That is 6.0
per-axis sigma, beyond which a 3-D Gaussian carries 7.5e-8 of its mass, so
enforcing it would cost the exact ``p(R) p(phi) p(z)`` factorisation that
makes every component separately overridable and buy nothing measurable. The
value is carried in ``MODELS`` for reference. The disc truncation is NOT in
this category: it clips 0.43 per cent of the exponential, so it is applied.
"""

# from __future__ import annotations

# from dataclasses import dataclass, field

# import astropy.units as u
# import numpy as np

# from .core import SFHBase, U_LENGTH, _R_MAX, _R_NODES, _SFR_DISC, _T_NODES
# # >>> KOROL19 EDIT 2: extra imports for the Korol disc normalisation >>>
# # The Korol disc surface density is built from the total disc SFR rather than
# # from the tabulated Sigma(R, t) grid, and the overridden accessors below have
# # to attach the same units core.py uses.
# from .core import U_DISC_NORM, _SFR_TOT_DISC
# from .sampling import PositionSampler as _BasePositionSampler
# # <<< END KOROL19 EDIT 2 <<<

# U_ANGLE = u.radian   # azimuths, as used internally and by cylindrical views
# U_SKY = u.deg        # sky and spherical longitudes/latitudes


# def _kpc(value, name: str = "value") -> float:
#     """Bare kpc float from a plain number or a length Quantity."""
#     if isinstance(value, u.Quantity):
#         return float(value.to_value(U_LENGTH))
#     return float(value)


# def _kpc_array(value, name: str = "value"):
#     """Bare 1-D kpc float array from plain numbers or a length Quantity.

#     Ravelled, so a Positions is always a flat list of systems however the
#     coordinates were shaped on the way in -- the same contract SFHBase applies
#     to ``T``, and the one every accessor here documents.
#     """
#     if isinstance(value, u.Quantity):
#         value = value.to_value(U_LENGTH)
#     out = np.atleast_1d(np.asarray(value, dtype=np.float64)).ravel()
#     if not np.all(np.isfinite(out)):
#         raise ValueError(f"{name} contains non-finite values.")
#     return out


# # ---------------------------------------------------------------------------
# # Model registry
# # ---------------------------------------------------------------------------
# # Each entry fixes the spatial distributions. The SFH itself is shared: only
# # where the stars are put differs between conventions. Values carry units so
# # the registry documents itself.
# # >>> KOROL19 EDIT 3: korol19 filled in; new keys added to both models >>>
# # Both entries now carry the same keys, so nothing downstream has to ask which
# # model it is holding before reading one.
# #
# #   bulge_shape    how bulge_scale maps to a per-axis Gaussian sigma. The two
# #                  papers write the same number, 0.5 kpc, in different
# #                  conventions; see _bulge_sigma.
# #   disc_scale     R_d of a fixed exponential disc, or None to take the radial
# #                  shape from the tabulated Sigma(R, t) instead.
# #   bulge_r_max    quoted bulge truncation. Carried for reference only; see
# #                  the module docstring for why it is not enforced.
# #   bulge_fraction default bulge/disc split: "sfh" for the time-dependent one
# #                  from the SFR tables, or a number for a fixed fraction.
# #   disc_mass,
# #   bulge_mass     component masses, where the paper quotes them.
# MODELS = {
#     "nelemans04": {
#         "reference": "Nelemans, Yungelson & Portegies Zwart (2004), MNRAS 349, 181",
#         "bulge_scale": 0.5 * u.kpc,   # the a in rho ~ exp(-(r/a)^2), spherical
#         "bulge_shape": "exp(-(r/a)^2)",
#         "hz": 200.0 * u.pc,           # disc p(z) ~ sech^2(z / hz)
#         "disc_scale": None,           # radial shape comes from Sigma(R, t)
#         "bulge_r_max": 3.0 * u.kpc,
#         "bulge_fraction": "sfh",
#         "disc_mass": None,
#         "bulge_mass": None,
#     },
#     "korol19": {
#         "reference": ("Korol, Rossi & Barausse (2019), MNRAS 483, 5518, "
#                       "eqs. 1-2 and table 1"),
#         "bulge_scale": 0.5 * u.kpc,   # the r_b in rho ~ exp(-r^2/(2 r_b^2))
#         "bulge_shape": "exp(-r^2/(2 r_b^2))",
#         "hz": 300.0 * u.pc,           # Z_d
#         "disc_scale": 2.5 * u.kpc,    # R_d
#         "bulge_r_max": 3.0 * u.kpc,   # r_b,max; not enforced, see the docstring
#         "bulge_fraction": "mass",     # M_b / (M_b + M_d) from table 1
#         "disc_mass": 5.0e10 * u.Msun,
#         "bulge_mass": 2.6e10 * u.Msun,
#     },
# }
# # <<< END KOROL19 EDIT 3 <<<
# DEFAULT_MODEL = "nelemans04"

# R_SUN = 8.5 * u.kpc          # Galactocentric distance of the Sun
# SUN_HEIGHT = -0.03 * u.kpc   # Sun's height above the plane

# FRAMES = ("galactocentric", "heliocentric")
# SYSTEMS = ("cartesian", "cylindrical", "spherical")

# # Rejection envelope for p(R | t) ~ R * Sigma(R, t): the per-node maximum of
# # R*Sigma, in Msun/Myr/kpc. Sigma is linear in t between nodes, and the maximum
# # of a blend never exceeds the blend of the maxima, so this envelope is valid
# # everywhere with no fudge factor. Kept as bare floats because it is compared
# # against bare interpolator output inside the rejection loop. Acceptance runs
# # ~12% in the early Galaxy to ~49% today.
# _R_GRID = np.linspace(0.0, _R_MAX, 20001)
# RSIGMA_MAX = np.array([
#     (_R_GRID * np.interp(_R_GRID, _R_NODES, _SFR_DISC[i])).max()
#     for i in range(_T_NODES.size)
# ])


# # >>> KOROL19 EDIT 4: constants and helpers for the fixed exponential disc >>>

# def _exp_disc_moment(R_d: float, R_max: float) -> float:
#     """``int_0^Rmax R exp(-R / R_d) dR``, in kpc^2.

#     The truncated first moment of the exponential disc, which is what
#     normalises both ``p(R) ~ R exp(-R / R_d)`` and the surface density that
#     reproduces a given total disc SFR. Closed form, so no quadrature:
#     ``R_d^2 [1 - e^-x (1 + x)]`` with ``x = R_max / R_d``.
#     """
#     x = R_max / R_d
#     return R_d ** 2 * (1.0 - np.exp(-x) * (1.0 + x))


# def _sample_exp_disc(rng, R_d: float, R_max: float, n: int,
#                      max_tries: int) -> np.ndarray:
#     """Draw ``n`` radii from ``p(R) ~ R exp(-R / R_d)`` truncated at ``R_max``.

#     Untruncated, ``R exp(-R / R_d)`` is a Gamma(shape 2, scale ``R_d``), which
#     numpy draws directly -- no rejection loop against an envelope, unlike the
#     SFH-shaped disc. Truncation is then exact by redrawing whatever lands
#     beyond ``R_max``, which for the Korol parameters is 0.43 per cent of draws
#     (``x = 7.6``), so one extra round clears essentially all of it.
#     """
#     out = np.empty(n, dtype=np.float64)
#     todo = np.arange(n)
#     for _ in range(max_tries):
#         if todo.size == 0:
#             break
#         draw = rng.gamma(2.0, R_d, todo.size)
#         keep = draw <= R_max
#         out[todo[keep]] = draw[keep]
#         todo = todo[~keep]
#     if todo.size:
#         raise RuntimeError(
#             f"Truncated exponential disc failed to converge for {todo.size} "
#             f"systems in {max_tries} rounds."
#         )
#     return out
# # <<< END KOROL19 EDIT 4 <<<


# def _check_frame(frame: str) -> str:
#     if frame not in FRAMES:
#         raise ValueError(f"frame must be one of {list(FRAMES)}, got {frame!r}.")
#     return frame


# def _check_system(system: str) -> str:
#     if system not in SYSTEMS:
#         raise ValueError(
#             f"system must be one of {list(SYSTEMS)}, got {system!r}."
#         )
#     return system


# # ---------------------------------------------------------------------------
# # Positions container
# # ---------------------------------------------------------------------------

# @dataclass
# class Positions:
#     """Sampled positions, viewable in either frame and any coordinate system.

#     Stores galactocentric Cartesian internally; every accessor is a
#     deterministic transform of that, so one sample can be read out many ways
#     without redrawing. All accessors return ``astropy`` Quantities.

#     Frames
#     ------
#     galactocentric
#         Origin at the Galactic centre. The Sun sits at
#         ``(r_sun, 0, sun_height)``, i.e. on the +x axis, so a heliocentric
#         distance is ``R^2 + r_sun^2 - 2 R r_sun cos(phi) + (z - sun_height)^2``
#         in galactocentric cylindrical components.
#     heliocentric
#         Origin at the Sun, axes parallel to the galactocentric ones.

#     Systems
#     -------
#     cartesian
#         ``(x, y, z)`` in kpc.
#     cylindrical
#         ``(R, phi, z)``: cylindrical radius in kpc, azimuth in radians
#         measured as ``atan2(y, x)`` and wrapped to ``[0, 2pi)``, height in
#         kpc.
#     spherical
#         Galactocentric: ``(r, lon, lat)`` in kpc and degrees, with
#         ``lon = atan2(y, x)``. Heliocentric: ``(d, l, b)``, i.e. Galactic
#         longitude and latitude, where ``l`` is measured from the direction of
#         the Galactic centre and increases toward positive y. The heliocentric
#         case deliberately uses the astronomical convention rather than
#         ``atan2(y, x)``, because that is what a sky position means.

#     Parameters
#     ----------
#     x, y, z : array_like or Quantity
#         Galactocentric Cartesian components. Plain numbers are read as kpc.
#     r_sun, sun_height : float or Quantity
#         Sun's Galactocentric radius and height above the plane. Plain numbers
#         are read as kpc.
#     in_bulge : array_like of bool, optional
#         Which systems came from the bulge. Carried alongside the coordinates
#         so it can never drift from the positions it describes; see
#         :attr:`bulge` and :attr:`disc`.
#     """

#     x: u.Quantity
#     y: u.Quantity
#     z: u.Quantity
#     r_sun: u.Quantity = field(default=R_SUN)
#     sun_height: u.Quantity = field(default=SUN_HEIGHT)
#     in_bulge: np.ndarray | None = field(default=None)

#     def __post_init__(self):
#         # Store bare kpc internally; expose Quantities through the accessors.
#         self._x = _kpc_array(self.x, "x")
#         self._y = _kpc_array(self.y, "y")
#         self._z = _kpc_array(self.z, "z")
#         if not (self._x.shape == self._y.shape == self._z.shape):
#             raise ValueError(
#                 f"x, y, z have shapes {self._x.shape}, {self._y.shape}, "
#                 f"{self._z.shape}; they must match."
#             )
#         if self.in_bulge is not None:
#             self.in_bulge = np.atleast_1d(
#                 np.asarray(self.in_bulge, dtype=bool)).ravel()
#             if self.in_bulge.shape != self._x.shape:
#                 raise ValueError(
#                     f"in_bulge has shape {self.in_bulge.shape}, expected "
#                     f"{self._x.shape} to match the coordinates."
#                 )
#         self._r_sun = _kpc(self.r_sun, "r_sun")
#         self._sun_height = _kpc(self.sun_height, "sun_height")
#         # Re-expose the fields themselves as Quantities.
#         self.x = self._x * U_LENGTH
#         self.y = self._y * U_LENGTH
#         self.z = self._z * U_LENGTH
#         self.r_sun = self._r_sun * U_LENGTH
#         self.sun_height = self._sun_height * U_LENGTH

#     # -- internals ---------------------------------------------------------

#     def _xyz(self, frame: str):
#         """Bare kpc Cartesian triple in the requested frame."""
#         _check_frame(frame)
#         if frame == "heliocentric":
#             return self._x - self._r_sun, self._y, self._z - self._sun_height
#         return self._x, self._y, self._z

#     # -- views -------------------------------------------------------------

#     def cartesian(self, frame: str = "galactocentric"):
#         """``(x, y, z)`` in kpc."""
#         x, y, z = self._xyz(frame)
#         return x * U_LENGTH, y * U_LENGTH, z * U_LENGTH

#     def cylindrical(self, frame: str = "galactocentric"):
#         """``(R, phi, z)`` in kpc, radians, kpc, with ``phi`` in ``[0, 2pi)``."""
#         x, y, z = self._xyz(frame)
#         # arctan2 returns (-pi, pi]; wrap to [0, 2pi) to match the convention
#         # sample_positions draws phi in, so a view round-trips to its input.
#         return (np.hypot(x, y) * U_LENGTH,
#                 np.arctan2(y, x) % (2.0 * np.pi) * U_ANGLE,
#                 z * U_LENGTH)

#     def spherical(self, frame: str = "galactocentric"):
#         """``(r, lon, lat)`` in kpc and degrees; ``(d, l, b)`` heliocentric."""
#         _check_frame(frame)
#         x, y, z = self._xyz(frame)
#         d_proj = np.hypot(x, y)
#         r = np.hypot(d_proj, z)
#         if frame == "heliocentric":
#             # Galactic convention: l measured from the Galactic centre
#             # direction, which is -x now that the Sun sits on +x, increasing
#             # toward +y. Rotating the zero point with the Sun keeps the same
#             # rotational sense as before, so l of a given star is unchanged.
#             lon = np.rad2deg(np.arctan2(y, -x))
#         else:
#             lon = np.rad2deg(np.arctan2(y, x))
#         lat = np.rad2deg(np.arctan2(z, d_proj))
#         return r * U_LENGTH, lon * U_SKY, lat * U_SKY

#     def sky(self):
#         """``(l, b, distance)`` in degrees, degrees and kpc."""
#         d, l, b = self.spherical("heliocentric")
#         return l, b, d

#     # -- convenience -------------------------------------------------------

#     NAMES = {
#         ("galactocentric", "cartesian"):   ("x", "y", "z"),
#         ("heliocentric", "cartesian"):     ("x", "y", "z"),
#         ("galactocentric", "cylindrical"): ("R", "phi", "z"),
#         ("heliocentric", "cylindrical"):   ("R", "phi", "z"),
#         ("galactocentric", "spherical"):   ("r", "lon", "lat"),
#         ("heliocentric", "spherical"):     ("d", "l", "b"),
#     }

#     def __getitem__(self, key) -> "Positions":
#         """Index or slice into a subset, carrying ``in_bulge`` along."""
#         return Positions(
#             x=self._x[key] * U_LENGTH,
#             y=self._y[key] * U_LENGTH,
#             z=self._z[key] * U_LENGTH,
#             r_sun=self.r_sun, sun_height=self.sun_height,
#             in_bulge=(None if self.in_bulge is None else self.in_bulge[key]),
#         )

#     def _require_mask(self, name: str) -> np.ndarray:
#         if self.in_bulge is None:
#             raise AttributeError(
#                 f"{name} needs the bulge/disc mask, which these Positions do "
#                 "not carry. Build them via PositionSampler.sample_positions, "
#                 "or pass in_bulge= when constructing them."
#             )
#         return self.in_bulge

#     @property
#     def bulge(self) -> "Positions":
#         """The bulge systems, as their own :class:`Positions`."""
#         return self[self._require_mask("bulge")]

#     @property
#     def disc(self) -> "Positions":
#         """The disc systems, as their own :class:`Positions`."""
#         return self[~self._require_mask("disc")]

#     @property
#     def bulge_fraction(self) -> float:
#         """Realized fraction of these systems that came from the bulge."""
#         return float(self._require_mask("bulge_fraction").mean())

#     @property
#     def sun_position(self) -> u.Quantity:
#         """Sun's galactocentric ``(x, y, z)`` as a length-3 Quantity in kpc."""
#         return np.array([self._r_sun, 0.0, self._sun_height]) * U_LENGTH

#     def get(self, frame: str = "galactocentric", system: str = "cartesian"):
#         """Return the triple for any ``(frame, system)`` pair."""
#         _check_frame(frame)
#         _check_system(system)
#         return getattr(self, system)(frame)

#     def as_dict(self, frame: str = "galactocentric",
#                 system: str = "cartesian") -> dict:
#         """Same as :meth:`get`, keyed by the component names for that view."""
#         return dict(zip(self.NAMES[(frame, system)], self.get(frame, system)))

#     def __len__(self) -> int:
#         return self._x.size

#     def __repr__(self) -> str:
#         split = ("" if self.in_bulge is None
#                  else f", {int(self.in_bulge.sum())} bulge / "
#                       f"{int((~self.in_bulge).sum())} disc")
#         return f"Positions({len(self)} systems, galactocentric kpc{split})"


# # ---------------------------------------------------------------------------
# # Sampler
# # ---------------------------------------------------------------------------

# # >>> KOROL19 EDIT 12: subclass the original so isinstance checks pass >>>
# # Base class changed from SFHBase to sampling.PositionSampler. Nothing is
# # inherited from it in practice -- every method below shadows the original's,
# # and the three super() calls in edits 9 and 11 pass straight through to
# # SFHBase, which is where those implementations actually live. It is done
# # purely so a sampler from this module IS a sampling.PositionSampler, because
# # plot.SFHPlotter type-checks against that class; without it every
# # position-based plot rejects a korol19 sampler.
# #
# # The one thing that must NOT be inherited is __init__: the original's would
# # run with its own defaults before this one overwrote them. So __init__ below
# # calls SFHBase.__init__ explicitly rather than super().__init__.
# class PositionSampler(_BasePositionSampler):  # <<< END KOROL19 EDIT 12 <<<
#     """Draw Galactic positions for systems born at time ``T``.

#     Every sampling method takes a scalar or array-like ``T`` and returns
#     ``len(T)`` positions as Quantities. Systems are assigned to the bulge or
#     the disc in proportion to their SFR contribution at ``T``; ``T`` follows
#     the unit and range conventions of :class:`SFHBase`.

#     **Nelemans et al. (2004), the default.** The bulge is spherical with
#     density ``rho(r) ~ exp(-(r/a)^2)``, ``a = 0.5`` kpc. The disc has a
#     separable ``sech^2(z / hz)`` vertical profile with ``hz = 200`` pc, uniform
#     azimuth, and a radial distribution whose CDF is the SFR-weighted annular
#     integral

#         P(R, t) = int_0^R SFR(R', t) 2 pi R' dR'
#                   / int_0^Rmax SFR(R', t) 2 pi R' dR',

#     i.e. ``p(R | t) ~ R * SFR(R, t)``, drawn here by rejection sampling. The
#     constant ``2 pi`` cancels in the normalisation.

#     # >>> KOROL19 EDIT 5: the Korol model described >>>
#     **Korol, Rossi & Barausse (2019).** Their equations 1 and 2. The bulge is
#     spherical with ``rho(r) ~ exp(-r^2 / (2 r_b^2))``, ``r_b = 0.5`` kpc --
#     note this is a per-axis sigma of ``r_b``, not ``r_b / sqrt(2)``, so it is
#     a sqrt(2) wider bulge than Nelemans' despite the identical printed number.
#     The disc keeps the separable ``sech^2(z / Z_d)`` form with ``Z_d = 300``
#     pc, uniform azimuth, and a FIXED exponential radial profile

#         p(R) ~ R exp(-R / R_d),   R_d = 2.5 kpc,   0 <= R <= 19 kpc,

#     with no time dependence: their ``rho_BP(t)`` is the plane-projected
#     Boissier & Prantzos (1999) star formation rate, a function of time alone,
#     so the SFH sets how many stars are born but not where in radius. The
#     bulge/disc split defaults to table 1's mass ratio, ``M_b / (M_b + M_d) =
#     2.6 / 7.6 = 0.342``, flat in time; pass ``bulge_fraction="sfh"`` to use
#     the time-dependent split from the SFR tables instead. See the module
#     docstring for the full comparison and for what is deliberately not
#     implemented.
#     # <<< END KOROL19 EDIT 5 <<<

#     **Supplying your own components.** :meth:`sample_positions` accepts ``R``,
#     ``phi``, ``z`` and ``in_bulge``; anything left as ``None`` is drawn. These
#     are galactocentric cylindrical, which is the model's natural
#     parametrisation: the disc factorises into ``p(R|T) p(phi) p(z)``, and the
#     isotropic bulge factorises the same way (Rayleigh R, uniform phi, normal
#     z). Because the three are independent, fixing any subset and drawing the
#     rest is exact rather than an override that distorts the distribution.

#     ``z`` may also be given heliocentric via ``z_frame="heliocentric"``, since
#     that is a constant shift along the same axis. ``R`` and ``phi`` cannot:
#     heliocentric ``R`` and ``phi`` each mix the galactocentric ``R`` and
#     ``phi``, so conditioning on one would need a joint draw the model does not
#     factorise into.

#     Parameters
#     ----------
#     model : str, default "nelemans04"
#         Which spatial convention to use. See ``MODELS``.
#     bulge_scale : float or Quantity, optional
#         The ``a`` in ``rho(r) ~ exp(-(r/a)^2)``. This is NOT the Gaussian
#         sigma; see :attr:`bulge_sigma`. Plain numbers are read as kpc.
#         Defaults to the model's value.
#     hz : float or Quantity, optional
#         Disc scale height. Plain numbers are read as kpc, so pass
#         ``200 * u.pc`` or ``0.2``. Defaults to the model's value.
#     r_sun, sun_height : float or Quantity
#         Sun's Galactocentric radius and height above the plane.
#     max_tries : int
#         Safety cap on rejection-sampling rounds.
#     # >>> KOROL19 EDIT 6a: two new constructor parameters >>>
#     disc_scale : float or Quantity, optional
#         The ``R_d`` of a fixed exponential disc, ``p(R) ~ R exp(-R / R_d)``.
#         Plain numbers are read as kpc. Defaults to the model's value, which
#         is ``None`` for ``nelemans04``: that model takes its radial shape
#         from the tabulated ``Sigma(R, t)`` instead, and passing ``disc_scale``
#         overrides it onto a fixed exponential.
#     bulge_fraction : {"sfh", "mass"}, float, or None
#         How systems are split between bulge and disc.
#         ``"sfh"`` uses the time-dependent share of the total SFR from the
#         tables, falling from 0.478 in the early Galaxy to 0.093 today.
#         ``"mass"`` uses the model's fixed ``M_b / (M_b + M_d)``, and needs a
#         model that quotes component masses. A float fixes the fraction
#         directly. ``None`` takes the model's default: ``"sfh"`` for
#         ``nelemans04``, ``"mass"`` (0.342) for ``korol19``.
#     # <<< END KOROL19 EDIT 6a <<<
#     """

#     def __init__(self, model: str = DEFAULT_MODEL, bulge_scale=None, hz=None,
#                  r_sun=R_SUN, sun_height=SUN_HEIGHT,
#                  # >>> KOROL19 EDIT 6b: new keyword arguments >>>
#                  disc_scale=None, bulge_fraction=None,
#                  # <<< END KOROL19 EDIT 6b <<<
#                  max_tries: int = 1000, **kwargs):
#         # >>> KOROL19 EDIT 12b: skip the base sampler's __init__ >>>
#         # Was super().__init__(**kwargs). Now that the base class is
#         # sampling.PositionSampler (edit 12), super() would run ITS __init__
#         # with its own model defaults before this one overwrote them. Go
#         # straight to SFHBase, which is what super() reached before.
#         SFHBase.__init__(self, **kwargs)
#         # <<< END KOROL19 EDIT 12b <<<
#         if model not in MODELS:
#             raise ValueError(
#                 f"Unknown model {model!r}; choose from {sorted(MODELS)}."
#             )
#         spec = MODELS[model]
#         # >>> KOROL19 EDIT 6c: korol19 is implemented, so the guard goes >>>
#         # The NotImplementedError that stood here fired whenever a model had
#         # no bulge_scale. Both models now carry one, so the remaining check is
#         # only that the caller supplied whatever a future model leaves blank.
#         if spec["bulge_scale"] is None and (bulge_scale is None or hz is None):
#             raise NotImplementedError(
#                 f"The {model!r} spatial model ({spec['reference']}) is not "
#                 "implemented yet; pass bulge_scale and hz explicitly, or use "
#                 f"model={DEFAULT_MODEL!r}."
#             )
#         # <<< END KOROL19 EDIT 6c <<<
#         self.model = model
#         # Bare kpc internally; the properties below expose Quantities.
#         self._bulge_scale = _kpc(
#             spec["bulge_scale"] if bulge_scale is None else bulge_scale,
#             "bulge_scale")
#         self._hz = _kpc(spec["hz"] if hz is None else hz, "hz")
#         self._r_sun = _kpc(r_sun, "r_sun")
#         self._sun_height = _kpc(sun_height, "sun_height")
#         if self._bulge_scale <= 0.0 or self._hz <= 0.0:
#             raise ValueError("bulge_scale and hz must be positive.")
#         self.max_tries = int(max_tries)
#         # >>> KOROL19 EDIT 6d: resolve disc_scale and the bulge/disc split >>>
#         disc_scale = (spec["disc_scale"] if disc_scale is None
#                       else disc_scale)
#         # Stays None for the SFH-shaped disc, which has no single scale length.
#         self._disc_scale = (None if disc_scale is None
#                             else _kpc(disc_scale, "disc_scale"))
#         if self._disc_scale is not None and self._disc_scale <= 0.0:
#             raise ValueError("disc_scale must be positive.")

#         if bulge_fraction is None:
#             bulge_fraction = spec["bulge_fraction"]
#         if bulge_fraction == "sfh":
#             # None internally: _bulge_fraction then defers to SFHBase.
#             self._fixed_bulge_fraction = None
#         elif bulge_fraction == "mass":
#             m_b, m_d = spec["bulge_mass"], spec["disc_mass"]
#             if m_b is None or m_d is None:
#                 raise ValueError(
#                     f"bulge_fraction='mass' needs component masses, which the "
#                     f"{model!r} model does not quote. Use 'sfh', or pass a "
#                     "number."
#                 )
#             total = (m_b + m_d).to_value(u.Msun)
#             self._fixed_bulge_fraction = float(m_b.to_value(u.Msun) / total)
#         else:
#             value = float(bulge_fraction)
#             if not 0.0 <= value <= 1.0:
#                 raise ValueError(
#                     f"bulge_fraction must be in [0, 1], got {value!r}."
#                 )
#             self._fixed_bulge_fraction = value
#         # <<< END KOROL19 EDIT 6d <<<

#     # -- configuration, as Quantities --------------------------------------

#     @property
#     def reference(self) -> str:
#         """Literature reference for the active spatial model."""
#         return MODELS[self.model]["reference"]

#     @property
#     def bulge_scale(self) -> u.Quantity:
#         """The ``a`` in ``rho(r) ~ exp(-(r/a)^2)``, in kpc."""
#         return self._bulge_scale * U_LENGTH

#     # >>> KOROL19 EDIT 8: bulge_scale means different things per model >>>
#     @property
#     def bulge_shape(self) -> str:
#         """The functional form ``bulge_scale`` parametrises, as written."""
#         return MODELS[self.model]["bulge_shape"]

#     @property
#     def bulge_sigma(self) -> u.Quantity:
#         """Per-axis Gaussian sigma in kpc, derived from ``bulge_scale``.

#         Both papers quote 0.5 kpc and mean different widths by it, because
#         they write the exponent differently. The joint density of three
#         independent ``N(0, sigma)`` draws is ``exp(-r^2 / (2 sigma^2))``, so:

#         ``exp(-(r/a)^2)``          (Nelemans) -> sigma = a / sqrt(2) = 0.354
#         ``exp(-r^2 / (2 r_b^2))``  (Korol)    -> sigma = r_b        = 0.500

#         Passing either paper's number through the other's convention misses
#         the bulge width by sqrt(2), which is why the convention is a property
#         of the model rather than a constant applied to ``bulge_scale``.
#         """
#         return self._bulge_sigma * U_LENGTH

#     @property
#     def _bulge_sigma(self) -> float:
#         """Bare kpc per-axis sigma, for the RNG calls."""
#         if self.bulge_shape == "exp(-r^2/(2 r_b^2))":
#             return self._bulge_scale
#         return self._bulge_scale / np.sqrt(2.0)
#     # <<< END KOROL19 EDIT 8 <<<

#     @property
#     def hz(self) -> u.Quantity:
#         """Disc scale height in kpc."""
#         return self._hz * U_LENGTH

#     @property
#     def r_sun(self) -> u.Quantity:
#         """Sun's Galactocentric radius in kpc."""
#         return self._r_sun * U_LENGTH

#     @property
#     def sun_height(self) -> u.Quantity:
#         """Sun's height above the Galactic plane in kpc."""
#         return self._sun_height * U_LENGTH

#     @property
#     def r_max(self) -> u.Quantity:
#         """Outer edge of the tabulated disc in kpc."""
#         return _R_MAX * U_LENGTH

#     # >>> KOROL19 EDIT 7: configuration added by the Korol model >>>
#     # Korol's R_d,max = 19 kpc coincides with the tabulated disc edge that
#     # r_max already reports, so no separate radial limit is needed.

#     @property
#     def disc_scale(self) -> u.Quantity | None:
#         """Exponential disc ``R_d`` in kpc, or None for the SFH-shaped disc."""
#         return (None if self._disc_scale is None
#                 else self._disc_scale * U_LENGTH)

#     @property
#     def bulge_r_max(self) -> u.Quantity | None:
#         """Bulge truncation radius the model quotes, in kpc, if any.

#         Reported, NOT enforced. For Korol this is 3 kpc, which is 6.0 per-axis
#         sigma; a 3-D Gaussian carries 7.5e-8 of its mass beyond that, and
#         truncating on the spherical radius would couple the R and z draws that
#         :meth:`sample_positions` keeps independent so each stays overridable.
#         """
#         value = MODELS[self.model]["bulge_r_max"]
#         return None if value is None else value.to(U_LENGTH)

#     @property
#     def disc_mass(self) -> u.Quantity | None:
#         """Total disc mass the model quotes, in Msun, if any."""
#         return MODELS[self.model]["disc_mass"]

#     @property
#     def bulge_mass(self) -> u.Quantity | None:
#         """Total bulge mass the model quotes, in Msun, if any."""
#         return MODELS[self.model]["bulge_mass"]

#     @property
#     def fixed_bulge_fraction(self) -> float | None:
#         """The flat bulge share in use, or None when the SFH split is active."""
#         return self._fixed_bulge_fraction
#     # <<< END KOROL19 EDIT 7 <<<

#     # -- component assignment ---------------------------------------------

#     # >>> KOROL19 EDIT 9: a fixed split as an alternative to the SFH one >>>
#     def _bulge_fraction(self, T: np.ndarray) -> np.ndarray:
#         """Bulge share at forward-time ``T``; assumes T already converted.

#         Defers to :meth:`SFHBase._bulge_fraction` unless a fixed fraction was
#         requested, in which case ``T`` only sets the shape of the result. Both
#         this and :meth:`SFHBase.bulge_fraction` therefore report whichever
#         split the sampler is actually using.
#         """
#         if self._fixed_bulge_fraction is None:
#             return super()._bulge_fraction(T)
#         return np.full(T.shape, self._fixed_bulge_fraction, dtype=np.float64)
#     # <<< END KOROL19 EDIT 9 <<<

#     def _in_bulge(self, T: np.ndarray) -> np.ndarray:
#         """Bulge mask at forward-time ``T``; assumes T already converted."""
#         return self.rng.random(T.size) < self._bulge_fraction(T)

#     def in_bulge(self, T) -> np.ndarray:
#         """Boolean mask: True where the system is drawn from the bulge.

#         A mask, so it carries no unit.

#         This is an INDEPENDENT draw from the one :meth:`sample_positions`
#         makes internally, so the two will not agree. To split a sampled
#         population, use the mask that travels with the result instead::

#             pos = sampler.sample_positions(T)
#             pos.bulge.cartesian()      # not pos.cartesian()[0][sampler.in_bulge(T)]

#         Use this method when you want the mask on its own, for instance to
#         fix the split across several draws by passing it back in as
#         ``in_bulge=``.
#         """
#         return self._in_bulge(self._as_T(T))

#     # -- individual components --------------------------------------------

#     def _sample_radius(self, T: np.ndarray) -> np.ndarray:
#         """Bare kpc disc radii at forward-time ``T``; assumes T converted."""
#         # >>> KOROL19 EDIT 10a: fixed exponential disc short-circuits >>>
#         # p(R) ~ R exp(-R / R_d) has no t dependence, so T fixes only how many
#         # radii to draw. This also means the model is defined at T = 0, where
#         # the SFH-shaped branch below has no disc star formation to sample.
#         if self._disc_scale is not None:
#             return _sample_exp_disc(self.rng, self._disc_scale, _R_MAX,
#                                     T.size, self.max_tries)
#         # <<< END KOROL19 EDIT 10a <<<
#         env = np.interp(T, _T_NODES, RSIGMA_MAX)
#         if np.any(env <= 0.0):
#             raise ValueError(
#                 "No disc star formation at the requested T (envelope is "
#                 "zero). The Galaxy-formation end of the range has no sources "
#                 "to draw from; check the unit and range of T."
#             )

#         R = np.empty(T.size, dtype=np.float64)
#         todo = np.arange(T.size)
#         for _ in range(self.max_tries):
#             if todo.size == 0:
#                 break
#             R_try = self.rng.uniform(0.0, _R_MAX, todo.size)
#             y_try = self.rng.uniform(0.0, 1.0, todo.size) * env[todo]
#             sigma = self._sfr(np.column_stack((T[todo], R_try)))
#             keep = y_try <= R_try * sigma
#             R[todo[keep]] = R_try[keep]
#             todo = todo[~keep]
#         # Tested after the loop, not at the top of the next round: a draw that
#         # finishes on the final allowed round has nothing left to do and must
#         # not be reported as a failure.
#         if todo.size:
#             raise RuntimeError(
#                 f"Rejection sampling failed to converge for {todo.size} "
#                 f"systems in {self.max_tries} rounds."
#             )
#         return R

#     def sample_radius(self, T) -> u.Quantity:
#         """Draw disc R in kpc from p(R | T) ~ R * SFR(R, T) by rejection.

#         Acceptance runs ~12% in the early Galaxy to ~49% today, so this draws
#         roughly 2-8 times ``len(T)`` candidates internally. It is the most
#         expensive part of a large population draw; supplying ``R`` to
#         :meth:`sample_positions` skips it entirely.

#         # >>> KOROL19 EDIT 10b: note the fixed-exponential case >>>
#         With a ``disc_scale`` set -- ``korol19`` by default -- none of the
#         above applies: ``p(R) ~ R exp(-R / R_d)`` is drawn directly as a
#         Gamma(2, ``R_d``) truncated at ``r_max``, which is one cheap draw per
#         system and is independent of ``T``.
#         # <<< END KOROL19 EDIT 10b <<<
#         """
#         return self._sample_radius(self._as_T(T)) * U_LENGTH

#     # >>> KOROL19 EDIT 11: the Korol disc, through the inherited accessors >>>
#     # A fixed exponential disc still has a surface density, so rather than
#     # leaving sfr_disc and disc_norm reporting the tabulated Sigma(R, t) that
#     # this model does not use, both are redefined for it. plot.py draws its
#     # analytic p(R) overlay from sfr_disc, so it follows the active model with
#     # no changes of its own.
#     #
#     # Korol's rho_BP(t) is a normalisation in t alone, fixed here by requiring
#     # the disc to form mass at the tabulated total disc SFR:
#     #
#     #     Sigma(R, t) = SFR_disc_total(t) exp(-R / R_d)
#     #                   / (2 pi int_0^Rmax R' exp(-R' / R_d) dR')
#     #
#     # so that int Sigma 2 pi R dR = SFR_disc_total(t) exactly. The SFH sets how
#     # many stars are born, the exponential sets where -- which is the split
#     # equation 1 makes.

#     def _sfr_disc(self, T: np.ndarray, R) -> np.ndarray:
#         """Bare disc SFR at forward-time ``T``; assumes T already converted."""
#         if self._disc_scale is None:
#             return super()._sfr_disc(T, R)
#         R = self._as_R(R, T.size)
#         total = np.interp(T, _T_NODES, _SFR_TOT_DISC)
#         norm = 2.0 * np.pi * _exp_disc_moment(self._disc_scale, _R_MAX)
#         out = total * np.exp(-R / self._disc_scale) / norm
#         return np.where((R < 0.0) | (R > _R_MAX), 0.0, out)

#     def disc_norm(self, T, hz=None) -> u.Quantity:
#         """Disc volume normalisation at T, in Msun kpc per time_unit.

#         For a fixed exponential disc the radial integral collapses: the
#         truncated moment in ``Sigma`` cancels the one in its normalisation, so
#         ``int R Sigma dR = SFR_disc_total(T) / (2 pi)`` and the whole
#         normalisation is ``hz * SFR_disc_total(T) / pi``, exactly linear in
#         the scale height as in the SFH-shaped case.
#         """
#         if self._disc_scale is None:
#             return super().disc_norm(T, hz)
#         if hz is None:
#             hz = self.hz
#         hz_kpc = _kpc(hz, "hz")
#         if not np.isfinite(hz_kpc) or hz_kpc <= 0.0:
#             raise ValueError(f"hz must be positive, got {hz!r}.")
#         total = np.interp(self._as_T(T), _T_NODES, _SFR_TOT_DISC)
#         return ((hz_kpc * total / np.pi) * U_DISC_NORM).to(self.unit_disc_norm)
#     # <<< END KOROL19 EDIT 11 <<<

#     def _sample_height(self, n: int) -> np.ndarray:
#         """Bare kpc heights from a sech^2(z / hz) profile via inverse CDF.

#         The full symmetric CDF is ``F(z) = (1 + tanh(z / hz)) / 2``, so
#         ``z = hz * arctanh(2u - 1)``. Sign falls out of the draw rather than
#         being applied afterwards. The clip guards ``arctanh(+-1) = +-inf``,
#         which ``uniform`` can reach at its low end; it caps ``|z|`` at 17.6
#         scale heights, beyond which the profile carries ~5e-16 of its mass.
#         """
#         u_draw = self.rng.uniform(-1.0, 1.0, n)
#         np.clip(u_draw, -1.0 + 1e-15, 1.0 - 1e-15, out=u_draw)
#         return self._hz * np.arctanh(u_draw)

#     def sample_height(self, n: int) -> u.Quantity:
#         """Draw ``n`` disc heights in kpc from a sech^2(z / hz) profile.

#         Takes a COUNT, not ``T``, unlike most of this class: the vertical
#         profile has no time dependence in this model.
#         """
#         return self._sample_height(n) * U_LENGTH

#     def sample_azimuth(self, n: int) -> u.Quantity:
#         """Draw ``n`` azimuths uniformly on [0, 2*pi), in radians.

#         Takes a COUNT, not ``T``; the azimuth distribution is
#         time-independent.
#         """
#         return self.rng.uniform(0.0, 2.0 * np.pi, n) * U_ANGLE

#     # -- the full draw -----------------------------------------------------

#     @staticmethod
#     def _given(value, n: int, unit, name: str):
#         """Coerce a supplied component to a bare length-n array in ``unit``."""
#         if value is None:
#             return None
#         if isinstance(value, u.Quantity):
#             value = value.to_value(unit)
#         value = np.atleast_1d(np.asarray(value, dtype=np.float64)).ravel()
#         if value.size == 1:
#             value = np.repeat(value, n)
#         elif value.size != n:
#             raise ValueError(
#                 f"{name} has length {value.size}, expected 1 or {n} to match T."
#             )
#         if not np.all(np.isfinite(value)):
#             raise ValueError(f"{name} contains non-finite values.")
#         return value

#     def sample_positions(self, T, R=None, phi=None, z=None, in_bulge=None,
#                          z_frame: str = "galactocentric") -> Positions:
#         """Draw positions, optionally fixing some galactocentric components.

#         Parameters
#         ----------
#         T : scalar or array_like
#             Birth times, in this instance's unit or as a Quantity.
#         R : array_like or Quantity, optional
#             Galactocentric cylindrical radius. Plain numbers are read as kpc.
#             Drawn if omitted.
#         phi : array_like or Quantity, optional
#             Galactocentric azimuth ``atan2(y, x)``. Plain numbers are read as
#             RADIANS; a bare array of degrees is silently misread, so wrap it as
#             ``my_phi * u.deg`` and the conversion is handled. Drawn if
#             omitted.
#         z : array_like or Quantity, optional
#             Height, in ``z_frame``. Plain numbers are read as kpc. Drawn if
#             omitted.
#         in_bulge : array_like of bool, optional
#             Which systems belong to the bulge. Drawn from the SFH if omitted.
#         z_frame : {"galactocentric", "heliocentric"}
#             Frame of a supplied ``z``. Heliocentric is accepted because it is
#             a constant shift along the same axis.

#         Returns
#         -------
#         Positions
#             Read out with ``.cartesian(frame)``, ``.cylindrical(frame)``,
#             ``.spherical(frame)``, ``.sky()`` or ``.as_dict(frame, system)``.
#             Every accessor returns Quantities. The bulge/disc mask used for
#             this draw travels with the result: ``.bulge`` and ``.disc`` give
#             the two subsets, and ``.in_bulge`` the raw mask.

#         Notes
#         -----
#         Supplied components must be galactocentric, since ``(R, phi, z)`` is
#         the parametrisation in which this model factorises. Heliocentric ``R``
#         or ``phi`` each mix the galactocentric ``R`` and ``phi``, so they
#         cannot be used; convert to galactocentric first.
#         """
#         _check_frame(z_frame)
#         T = self._as_T(T)
#         n = T.size

#         R = self._given(R, n, U_LENGTH, "R")
#         phi = self._given(phi, n, U_ANGLE, "phi")
#         z = self._given(z, n, U_LENGTH, "z")
#         if z is not None and z_frame == "heliocentric":
#             z = z + self._sun_height

#         if R is not None:
#             if np.any(R < 0.0):
#                 raise ValueError("R must be non-negative.")
#             if np.any(R > _R_MAX):
#                 raise ValueError(
#                     f"R reaches {R.max():g} kpc, beyond the tabulated disc "
#                     f"edge at {_R_MAX:g} kpc. The star formation history is "
#                     "not defined out there, so a system placed there has no "
#                     "model behind it."
#                 )

#         if in_bulge is None:
#             bulge = self._in_bulge(T)
#         else:
#             bulge = np.atleast_1d(np.asarray(in_bulge, dtype=bool)).ravel()
#             if bulge.size == 1:
#                 bulge = np.repeat(bulge, n)
#             elif bulge.size != n:
#                 raise ValueError(
#                     f"in_bulge has length {bulge.size}, expected 1 or {n}."
#                 )

#         out_R = np.empty(n)
#         out_z = np.empty(n)

#         # The bulge in cylindrical coordinates: three independent N(0, sigma)
#         # draws give Rayleigh(sigma) in R and N(0, sigma) in z, with uniform
#         # phi. Identical to sampling xyz directly, but keeps every component
#         # separately overridable.
#         n_bulge = int(bulge.sum())
#         if n_bulge:
#             out_R[bulge] = (R[bulge] if R is not None
#                             else self.rng.rayleigh(self._bulge_sigma, n_bulge))
#             out_z[bulge] = (z[bulge] if z is not None
#                             else self.rng.normal(0.0, self._bulge_sigma,
#                                                  n_bulge))

#         disc = ~bulge
#         n_disc = int(disc.sum())
#         if n_disc:
#             out_R[disc] = (R[disc] if R is not None
#                            else self._sample_radius(T[disc]))
#             out_z[disc] = (z[disc] if z is not None
#                            else self._sample_height(n_disc))

#         out_phi = (phi if phi is not None
#                    else self.rng.uniform(0.0, 2.0 * np.pi, n))

#         return Positions(
#             x=out_R * np.cos(out_phi) * U_LENGTH,
#             y=out_R * np.sin(out_phi) * U_LENGTH,
#             z=out_z * U_LENGTH,
#             r_sun=self.r_sun, sun_height=self.sun_height,
#             in_bulge=bulge,
#         )

#     # -- thin wrappers -----------------------------------------------------

#     def sample_xyz(self, T, **kwargs):
#         """Galactocentric Cartesian coordinates in kpc, each of ``len(T)``."""
#         return self.sample_positions(T, **kwargs).cartesian("galactocentric")

#     def sample_galactic(self, T, **kwargs):
#         """Heliocentric ``(l, b, distance)`` in degrees, degrees and kpc."""
#         return self.sample_positions(T, **kwargs).sky()

#     # -- frame conversion --------------------------------------------------

#     def to_galactic(self, x, y, z):
#         """Convert galactocentric ``(x, y, z)`` to ``(l, b, dist)``.

#         Accepts plain kpc values or Quantities; returns degrees, degrees and
#         kpc. Equivalent to building a :class:`Positions` and calling
#         :meth:`Positions.sky`.
#         """
#         return Positions(x=x, y=y, z=z, r_sun=self.r_sun,
#                          sun_height=self.sun_height).sky()