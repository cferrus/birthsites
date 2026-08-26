"""Stochastic position sampling from the SFH-shaped Galactic distribution."""

from __future__ import annotations

import numpy as np

from .core import SFHBase
from .data import R_MAX, SFR_R_disc, SFR_disc, SFR_t

# Exact rejection envelope for p(R | t) ~ R * Sigma(R, t): the per-node maximum
# of R*Sigma. Because Sigma is linear in t between nodes, the blend of the node
# maxima is always >= the maximum of the blend, so this envelope is valid
# everywhere without a fudge factor.
_R_GRID = np.linspace(0.0, R_MAX, 20001)
RSIGMA_MAX = np.array([
    (_R_GRID * np.interp(_R_GRID, SFR_R_disc, SFR_disc[i])).max()
    for i in range(SFR_t.size)
])

R_SUN = 8.5        # kpc, Galactocentric distance of the Sun
SUN_HEIGHT = -0.03  # kpc, Sun's height below the plane
HZ_DISC = 0.2      # kpc, disc sech^2 scale height
BULGE_SIGMA = 0.5  # kpc, Gaussian bulge scale


class PositionSampler(SFHBase):
    """Draw Galactic positions for systems born at time ``T``.

    Every sampling method takes a scalar or array-like ``T`` and returns
    arrays of ``len(T)``. Systems are assigned to the bulge or the disc in
    proportion to their SFR contribution at ``T``. ``T`` follows whichever
    convention was chosen at construction; see :class:`SFHBase`.

    Parameters
    ----------
    hz : float
        Disc scale height in kpc (sech^2 vertical profile).
    bulge_sigma : float
        Gaussian scale of the bulge in kpc, applied to all three axes.
    balanced_z : bool, default True
        Force exactly equal numbers of positive and negative disc heights,
        reproducing the alternating-sign behaviour without global state.
    max_tries : int
        Safety cap on rejection-sampling rounds.
    """

    def __init__(self, hz=HZ_DISC, bulge_sigma=BULGE_SIGMA,
                 balanced_z=True, max_tries=1000, **kwargs):
        super().__init__(**kwargs)
        self.hz = float(hz)
        self.bulge_sigma = float(bulge_sigma)
        self.balanced_z = bool(balanced_z)
        self.max_tries = int(max_tries)

    # -- component assignment ---------------------------------------------

    def _in_bulge(self, T: np.ndarray) -> np.ndarray:
        """Bulge mask at forward-time ``T``; assumes T already converted."""
        return self.rng.random(T.size) < self._bulge_fraction(T)

    def in_bulge(self, T) -> np.ndarray:
        """Boolean mask: True where the system is drawn from the bulge."""
        return self._in_bulge(self._as_T(T))

    # -- disc radius -------------------------------------------------------

    def _sample_radius(self, T: np.ndarray) -> np.ndarray:
        """Draw R at forward-time ``T``; assumes T already converted."""
        env = np.interp(T, SFR_t, RSIGMA_MAX)
        if np.any(env <= 0.0):
            raise ValueError(
                "No disc star formation at the requested T (envelope is "
                "zero). The Galaxy-formation end of the range has no sources "
                "to draw from; check that T is in this instance's convention."
            )

        R = np.empty(T.size, dtype=np.float64)
        todo = np.arange(T.size)
        for _ in range(self.max_tries):
            if todo.size == 0:
                return R
            R_try = self.rng.uniform(0.0, R_MAX, todo.size)
            y_try = self.rng.uniform(0.0, 1.0, todo.size) * env[todo]
            sigma = self._sfr(np.column_stack((T[todo], R_try)))
            keep = y_try <= R_try * sigma
            R[todo[keep]] = R_try[keep]
            todo = todo[~keep]
        raise RuntimeError(
            f"Rejection sampling failed to converge for {todo.size} systems "
            f"in {self.max_tries} rounds."
        )

    def sample_radius(self, T) -> np.ndarray:
        """Draw R in kpc from p(R | T) ~ R * Sigma(R, T) by rejection."""
        return self._sample_radius(self._as_T(T))

    # -- disc height -------------------------------------------------------

    def sample_height(self, n: int) -> np.ndarray:
        """Draw z in kpc from a sech^2(z / hz) profile via inverse CDF."""
        u = self.rng.random(n)
        np.clip(u, 0.0, 1.0 - 1e-15, out=u)   # arctanh diverges at u = 1
        magnitude = self.hz * np.arctanh(u)
        if self.balanced_z:
            sign = np.ones(n)
            sign[: n // 2] = -1.0
            self.rng.shuffle(sign)
        else:
            sign = self.rng.choice([-1.0, 1.0], size=n)
        return sign * magnitude

    def sample_azimuth(self, n: int) -> np.ndarray:
        """Draw phi uniformly on [0, 2*pi)."""
        return self.rng.uniform(0.0, 2.0 * np.pi, n)

    # -- full positions ----------------------------------------------------

    def _sample_xyz(self, T: np.ndarray):
        """Cartesian draw at forward-time ``T``; assumes T already converted."""
        n = T.size
        x = np.empty(n)
        y = np.empty(n)
        z = np.empty(n)

        bulge = self._in_bulge(T)
        n_bulge = int(bulge.sum())
        if n_bulge:
            draw = self.rng.normal(0.0, self.bulge_sigma, (n_bulge, 3))
            x[bulge], y[bulge], z[bulge] = draw.T

        disc = ~bulge
        n_disc = int(disc.sum())
        if n_disc:
            R = self._sample_radius(T[disc])
            phi = self.sample_azimuth(n_disc)
            x[disc] = R * np.cos(phi)
            y[disc] = R * np.sin(phi)
            z[disc] = self.sample_height(n_disc)

        return x, y, z

    def sample_xyz(self, T) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Galactocentric Cartesian coordinates in kpc, each of ``len(T)``."""
        return self._sample_xyz(self._as_T(T))

    def sample_galactic(self, T) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Heliocentric ``(l, b, distance)`` in degrees, degrees and kpc."""
        return self.to_galactic(*self._sample_xyz(self._as_T(T)))

    # -- frame conversion --------------------------------------------------

    @staticmethod
    def to_galactic(x, y, z, r_sun: float = R_SUN,
                    sun_height: float = SUN_HEIGHT):
        """Convert Galactocentric ``(x, y, z)`` in kpc to ``(l, b, dist)``.

        The Sun sits at ``(0, r_sun, sun_height)``; ``l`` increases toward
        negative x, matching the original quadrant convention.
        """
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        z = np.atleast_1d(np.asarray(z, dtype=np.float64))

        dy = y - r_sun
        dz = z - sun_height
        d_proj = np.hypot(x, dy)
        dist = np.sqrt(d_proj ** 2 + dz ** 2)

        lon = np.rad2deg(np.arctan2(-x, -dy))
        lat = np.rad2deg(np.arctan2(dz, d_proj))
        return lon, lat, dist
