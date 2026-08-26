"""Optional plotting helpers. Importing this module requires matplotlib."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from .data import R_MAX, SFR_R_disc, SFR_t, T_MAX, T_MIN
from .sampling import PositionSampler, R_SUN

AGE_LABEL = "stellar age [Myr]"

_trapz = getattr(np, "trapezoid", np.trapz)


class SFHPlotter:
    """Diagnostic plots for an :class:`SFHBase` or :class:`PositionSampler`.

    Every method draws onto ``ax`` (created if omitted) and returns it, so
    panels compose into user-built figures. Methods that need samples accept a
    precomputed ``xyz`` tuple to avoid redrawing the same population.

    Time axes are labelled and oriented in the attached model's own ``T``
    convention, and plots over the full history carry a secondary top axis in
    stellar age.

    Parameters
    ----------
    model : SFHBase or PositionSampler, optional
        Defaults to a fresh ``PositionSampler``. Sampling-based plots require
        a ``PositionSampler``.
    """

    def __init__(self, model=None):
        self.model = model if model is not None else PositionSampler()

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _ax(ax, **kwargs):
        return ax if ax is not None else plt.subplots(**kwargs)[1]

    def _sampler(self) -> PositionSampler:
        if not isinstance(self.model, PositionSampler):
            raise TypeError(
                "This plot needs a PositionSampler; the attached model is a "
                f"{type(self.model).__name__}."
            )
        return self.model

    def _add_age_axis(self, ax):
        """Attach a top axis showing stellar age alongside the T axis."""
        secax = ax.secondary_xaxis(
            "top", functions=(self.model.age_at, self.model.T_from_age))
        secax.set_xlabel(AGE_LABEL)
        return secax

    def _xyz(self, T, n, xyz):
        """Return (x, y, z), sampling n systems at time T if not supplied."""
        if xyz is not None:
            return tuple(np.asarray(c, dtype=np.float64) for c in xyz)
        if T is None:
            raise ValueError("Provide either T (with n) or precomputed xyz.")
        T = np.atleast_1d(np.asarray(T, dtype=np.float64)).ravel()
        if T.size == 1:
            T = np.repeat(T, n)
        return self._sampler().sample_xyz(T)

    def _T_title(self, T):
        """Title fragment naming both the birth time and the resulting age."""
        return f"T = {float(T):g} Myr (age {float(self.model.age_at(T)):g} Myr)"

    # -- the tables themselves --------------------------------------------

    def sfr_map(self, ax=None, n_t=400, n_r=400, log_color=True,
                age_axis=True, **kw):
        """Disc SFR surface density over the (T, R) plane."""
        ax = self._ax(ax)
        t = np.linspace(T_MIN, T_MAX, n_t)
        r = np.linspace(0.0, R_MAX, n_r)
        tt, rr = np.meshgrid(t, r, indexing="ij")
        sigma = self.model.sfr_disc(tt.ravel(), rr.ravel()).reshape(tt.shape)

        norm = None
        if log_color:
            positive = sigma[sigma > 0]
            if positive.size:
                norm = LogNorm(vmin=positive.min(), vmax=sigma.max())

        mesh = ax.pcolormesh(t, r, sigma.T, norm=norm, shading="auto", **kw)
        ax.figure.colorbar(mesh, ax=ax,
                           label=r"$\Sigma_{\rm SFR}$ [M$_\odot$ yr$^{-1}$ kpc$^{-2}$]")
        ax.set_xlabel(self.model.T_label)
        ax.set_ylabel("R [kpc]")
        if age_axis:
            self._add_age_axis(ax)
        return ax

    def total_sfr(self, ax=None, components=("total", "disc", "bulge"),
                  age_axis=True, **kw):
        """Total SFR against time for the requested components."""
        ax = self._ax(ax)
        t = np.linspace(T_MIN, T_MAX, 1000)
        for name in components:
            ax.plot(t, self.model.total_sfr(t, name), label=name, **kw)
        nodes = self.model.T_from_age(self.model.age_at(SFR_t))
        ax.scatter(nodes, self.model.total_sfr(nodes), s=12, zorder=3,
                   color="k", label="table nodes")
        ax.set_xlabel(self.model.T_label)
        ax.set_ylabel(r"SFR [M$_\odot$ yr$^{-1}$]")
        ax.legend()
        if age_axis:
            self._add_age_axis(ax)
        return ax

    def cumulative_mass(self, ax=None, age_axis=True, **kw):
        """Stellar mass formed up to T."""
        ax = self._ax(ax)
        t = np.linspace(T_MIN, T_MAX, 1000)
        ax.plot(t, self.model.cumulative_mass(t), **kw)
        ax.set_xlabel(self.model.T_label)
        ax.set_ylabel(r"$M_\star$ formed [M$_\odot$]")
        if age_axis:
            self._add_age_axis(ax)
        return ax

    # -- sampler validation ------------------------------------------------

    def radial_distribution(self, T, n=200_000, ax=None, bins=100, **kw):
        """Sampled disc radii against the analytic p(R|T) ~ R*Sigma(R,T)."""
        ax = self._ax(ax)
        sampler = self._sampler()
        R = sampler.sample_radius(np.repeat(float(T), n))
        ax.hist(R, bins=bins, range=(0.0, R_MAX), density=True,
                alpha=0.5, label="sampled", **kw)

        grid = np.linspace(0.0, R_MAX, 2000)
        pdf = grid * self.model.sfr_disc(np.full_like(grid, T), grid)
        ax.plot(grid, pdf / _trapz(pdf, grid), lw=2,
                label=r"$\propto R\,\Sigma(R)$")

        ax.set_xlabel("R [kpc]")
        ax.set_ylabel("p(R)")
        ax.set_title(self._T_title(T))
        ax.legend()
        return ax

    def height_distribution(self, n=200_000, ax=None, bins=100, **kw):
        """Sampled disc heights against the sech^2 profile."""
        ax = self._ax(ax)
        sampler = self._sampler()
        z = sampler.sample_height(n)
        limit = 5.0 * sampler.hz
        ax.hist(z, bins=bins, range=(-limit, limit), density=True,
                alpha=0.5, label="sampled", **kw)

        grid = np.linspace(-limit, limit, 1000)
        pdf = np.cosh(grid / sampler.hz) ** -2 / (2.0 * sampler.hz)
        ax.plot(grid, pdf, lw=2, label=r"sech$^2(z/h_z)$")

        ax.set_xlabel("z [kpc]")
        ax.set_ylabel("p(z)")
        ax.legend()
        return ax

    # -- the population ----------------------------------------------------

    def _density(self, ax, u, v, bins, extent, log_color, **kw):
        norm = LogNorm() if log_color else None
        counts, xe, ye = np.histogram2d(u, v, bins=bins, range=extent)
        mesh = ax.pcolormesh(xe, ye, counts.T, norm=norm, shading="auto", **kw)
        ax.figure.colorbar(mesh, ax=ax, label="systems / cell")
        ax.set_aspect("equal")
        return ax

    def face_on(self, T=None, n=200_000, xyz=None, ax=None, bins=300,
                span=R_MAX, log_color=True, sun=True, **kw):
        """Galactic x-y density, viewed from the north Galactic pole."""
        ax = self._ax(ax)
        x, y, _ = self._xyz(T, n, xyz)
        self._density(ax, x, y, bins, [[-span, span], [-span, span]],
                      log_color, **kw)
        if sun:
            ax.plot(0.0, R_SUN, marker="*", ms=14, color="gold",
                    mec="k", mew=0.5, zorder=3, label="Sun")
            ax.legend(loc="upper right")
        ax.set_xlabel("x [kpc]")
        ax.set_ylabel("y [kpc]")
        return ax

    def edge_on(self, T=None, n=200_000, xyz=None, ax=None, bins=300,
                span=R_MAX, z_span=2.0, log_color=True, **kw):
        """Galactic x-z density, viewed within the plane."""
        ax = self._ax(ax)
        x, _, z = self._xyz(T, n, xyz)
        self._density(ax, x, z, bins, [[-span, span], [-z_span, z_span]],
                      log_color, **kw)
        ax.set_xlabel("x [kpc]")
        ax.set_ylabel("z [kpc]")
        return ax

    def sky_map(self, T=None, n=200_000, xyz=None, ax=None, bins=(360, 180),
                log_color=True, galactic_orientation=True, **kw):
        """Heliocentric (l, b) density on a Mollweide projection.

        With ``galactic_orientation=True`` the longitude axis increases to the
        left, following the astronomical convention, and the tick labels are
        relabelled accordingly.
        """
        if ax is None:
            ax = plt.subplots(subplot_kw={"projection": "mollweide"})[1]
        lon, lat, _ = PositionSampler.to_galactic(*self._xyz(T, n, xyz))

        # Matplotlib's Mollweide increases rightward; Galactic l increases
        # leftward, so negate before binning and relabel the ticks below.
        plot_lon = -lon if galactic_orientation else lon

        counts, le, be = np.histogram2d(
            np.deg2rad(plot_lon), np.deg2rad(lat), bins=bins,
            range=[[-np.pi, np.pi], [-np.pi / 2, np.pi / 2]],
        )
        norm = (LogNorm(vmin=max(counts.min(), 1.0), vmax=counts.max())
                if log_color else None)
        mesh = ax.pcolormesh(le, be, counts.T, norm=norm, shading="auto", **kw)
        ax.figure.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.05,
                           label="systems / cell")

        if galactic_orientation:
            ticks = np.deg2rad([-150, -120, -90, -60, -30, 0,
                                30, 60, 90, 120, 150])
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{int(round(np.rad2deg(-t))) % 360}\u00b0"
                                for t in ticks])
            ax.set_xlabel("Galactic longitude $l$")
            ax.set_ylabel("Galactic latitude $b$")

        ax.grid(True, alpha=0.3)
        return ax

    def distance_distribution(self, T=None, n=200_000, xyz=None, ax=None,
                              bins=100, **kw):
        """Heliocentric distance histogram."""
        ax = self._ax(ax)
        _, _, dist = PositionSampler.to_galactic(*self._xyz(T, n, xyz))
        ax.hist(dist, bins=bins, **kw)
        ax.set_xlabel("distance [kpc]")
        ax.set_ylabel("systems")
        return ax

    # -- one-call overview -------------------------------------------------

    def summary(self, T, n=200_000, figsize=(13, 10)):
        """Four-panel overview of a population born at time ``T``."""
        T_arr = np.repeat(float(T), n)
        xyz = self._sampler().sample_xyz(T_arr)

        fig, axes = plt.subplots(2, 2, figsize=figsize)
        self.face_on(xyz=xyz, ax=axes[0, 0])
        self.edge_on(xyz=xyz, ax=axes[0, 1])
        self.radial_distribution(T, n=min(n, 50_000), ax=axes[1, 0])
        self.distance_distribution(xyz=xyz, ax=axes[1, 1])
        fig.suptitle(f"Population born at {self._T_title(T)}")
        fig.tight_layout()
        return fig
