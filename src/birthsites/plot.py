"""Optional plotting helpers. Importing this module requires matplotlib."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter
from scipy.integrate import trapezoid

from .core import U_LENGTH
from .data import R_MAX, SFR_t
from .sampling import PositionSampler, R_SUN

# Bare kpc copies of the module-level constants. Matplotlib does not accept
# Quantities, and the model may report time in a unit other than the tabulated
# Myr, so this module strips units at the boundary and works on floats
# throughout: every value handed to an axis is already in the unit its label
# names.
_R_MAX = float(R_MAX.to_value(U_LENGTH))
_R_SUN = float(R_SUN.to_value(U_LENGTH))

# Colour-blind-safe colours (Okabe & Ito 2008) and line styles for the SFR
# components, so the curves stay distinguishable without colour too.
_COMPONENT_STYLE = {
    "total": {"color": "#0072B2", "linestyle": "-"},
    "disc": {"color": "#E69F00", "linestyle": "--"},
    "bulge": {"color": "#009E73", "linestyle": ":"},
}


class SFHPlotter:
    """Diagnostic plots for an :class:`SFHBase` or :class:`PositionSampler`.

    Every method draws onto ``ax`` (created if omitted) and returns it, so
    panels compose into user-built figures. Methods that need samples accept a
    precomputed ``xyz`` tuple to avoid redrawing the same population.

    Time axes are labelled and drawn in the attached model's own ``time_unit``
    -- a model built with ``time_unit="Gyr"`` gets Gyr on the axis, not Myr --
    and plots over the full history carry a secondary top axis in stellar age.
    Rate axes follow the same convention, so their labels are read off
    ``model.unit_sfr`` rather than hardcoded.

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

    def _T_grid(self, n: int) -> np.ndarray:
        """Bare ``n``-point grid over the full history, in the model's unit."""
        lo, hi = self.model.T_range.value
        return np.linspace(lo, hi, n)

    @property
    def _age_label(self) -> str:
        return f"stellar age [{self.model.time_unit}]"

    def _add_age_axis(self, ax):
        """Attach a top axis showing stellar age alongside the T axis.

        ``age_at`` and ``T_from_age`` return Quantities, but matplotlib calls
        these on bare arrays and cannot consume a Quantity back, so both
        directions are unwrapped here.
        """
        secax = ax.secondary_xaxis(
            "top",
            functions=(lambda v: np.asarray(self.model.age_at(v).value),
                       lambda v: np.asarray(self.model.T_from_age(v).value)),
        )
        secax.set_xlabel(self._age_label)
        return secax

    def _T_values(self, T) -> np.ndarray:
        """Bare 1-D ``T`` in the model's ``time_unit``.

        A Quantity is converted rather than stripped, so ``13 * u.Gyr`` means
        13 Gyr whatever unit the model works in. Plain numbers are read in
        the model's ``time_unit``, as everywhere else in the package.
        """
        if isinstance(T, u.Quantity):
            T = T.to_value(self.model.unit_time)
        return np.atleast_1d(np.asarray(T, dtype=np.float64)).ravel()

    def _single_T(self, T) -> float:
        """One birth time as a bare float in the model's ``time_unit``."""
        values = self._T_values(T)
        if values.size != 1:
            raise ValueError(
                f"Expected a single birth time, got {values.size} values."
            )
        return float(values[0])

    def _xyz(self, T, n, xyz):
        """Bare kpc ``(x, y, z)``, sampling ``n`` systems at ``T`` if needed.

        Always returns floats, whether the coordinates were sampled here or
        handed in: a supplied Quantity is converted, and supplied plain
        numbers are taken to be kpc.
        """
        if xyz is not None:
            return tuple(
                np.atleast_1d(np.asarray(
                    c.to_value(U_LENGTH) if isinstance(c, u.Quantity) else c,
                    dtype=np.float64))
                for c in xyz
            )
        if T is None:
            raise ValueError("Provide either T (with n) or precomputed xyz.")
        T = self._T_values(T)
        if T.size == 1:
            T = np.repeat(T, n)
        pos = self._sampler().sample_positions(T)
        return tuple(c.to_value(U_LENGTH) for c in pos.cartesian())

    def _sky(self, T, n, xyz):
        """Bare ``(l, b, distance)`` in deg, deg, kpc."""
        x, y, z = self._xyz(T, n, xyz)
        l, b, dist = self._sampler().to_galactic(x, y, z)
        return (l.to_value(u.deg), b.to_value(u.deg),
                dist.to_value(U_LENGTH))

    def _T_title(self, T):
        """Title fragment naming both the birth time and the resulting age."""
        T = self._single_T(T)
        unit = self.model.time_unit
        age = float(np.atleast_1d(self.model.age_at(T).value)[0])
        return f"T = {T:g} {unit} (age {age:g} {unit})"

    def _sfr_label(self, unit) -> str:
        return f"SFR [{unit.to_string('latex_inline')}]"

    @staticmethod
    def _label_y_with_scale(ax, ymax, name, unit):
        """Put the y axis's power of ten in its label.

        Matplotlib otherwise prints it as offset text above the axis, where it
        collides with the stellar-age axis on top.
        """
        unit_text = unit.to_string("latex_inline")
        exp = int(np.floor(np.log10(ymax))) if ymax > 0 else 0
        if abs(exp) < 3:
            ax.set_ylabel(f"{name} [{unit_text}]")
            return
        scale = 10.0 ** exp
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / scale:g}"))
        ax.set_ylabel(f"{name} [$10^{{{exp}}}$ {unit_text}]")

    # -- the tables themselves --------------------------------------------

    def sfr_map(self, ax=None, n_t=400, n_r=400, log_color=True,
                age_axis=True, **kw):
        """Disc SFR surface density over the (T, R) plane."""
        ax = self._ax(ax)
        t = self._T_grid(n_t)
        r = np.linspace(0.0, _R_MAX, n_r)
        tt, rr = np.meshgrid(t, r, indexing="ij")
        sigma = self.model.sfr_disc(tt.ravel(), rr.ravel()).value.reshape(
            tt.shape)

        norm = None
        if log_color:
            positive = sigma[sigma > 0]
            if positive.size:
                norm = LogNorm(vmin=positive.min(), vmax=sigma.max())

        mesh = ax.pcolormesh(t, r, sigma.T, norm=norm, shading="auto", **kw)
        ax.figure.colorbar(
            mesh, ax=ax,
            label=r"$\Sigma_{\rm SFR}$ ["
                  + self.model.unit_sfr_surf.to_string("latex_inline") + "]")
        ax.set_xlabel(self.model.T_label)
        ax.set_ylabel("R [kpc]")
        if age_axis:
            self._add_age_axis(ax)
        return ax

    def total_sfr(self, ax=None, components=("total", "disc", "bulge"),
                  age_axis=True, **kw):
        """Total SFR against time for the requested components."""
        ax = self._ax(ax)
        t = self._T_grid(1000)
        ymax = 0.0
        for name in components:
            y = self.model.total_sfr(t, name).value
            ymax = max(ymax, float(np.max(y)))
            ax.plot(t, y, label=name, **{**_COMPONENT_STYLE.get(name, {}), **kw})
        # The tabulated time nodes, converted from Myr into the model's unit,
        # so the markers land on the curve rather than on raw Myr values.
        nodes = self.model.from_myr(SFR_t).value
        ax.scatter(nodes, self.model.total_sfr(nodes).value, s=12, zorder=3,
                   color="k", label="table nodes")
        ax.set_xlabel(self.model.T_label)
        self._label_y_with_scale(ax, ymax, "SFR", self.model.unit_sfr)
        ax.legend()
        if age_axis:
            self._add_age_axis(ax)
        return ax

    def cumulative_mass(self, ax=None, age_axis=True, **kw):
        """Stellar mass formed up to T."""
        ax = self._ax(ax)
        t = self._T_grid(1000)
        y = self.model.cumulative_mass(t).value
        ax.plot(t, y, **kw)
        ax.set_xlabel(self.model.T_label)
        self._label_y_with_scale(ax, float(np.max(y)), r"$M_\star$ formed",
                                 self.model.unit_mass)
        if age_axis:
            self._add_age_axis(ax)
        return ax

    # -- sampler validation ------------------------------------------------

    def radial_distribution(self, T, n=200_000, ax=None, bins=100, **kw):
        """Sampled disc radii against the analytic p(R|T) ~ R*Sigma(R,T)."""
        ax = self._ax(ax)
        sampler = self._sampler()
        T = self._single_T(T)
        R = sampler.sample_radius(np.repeat(T, n)).to_value(U_LENGTH)
        ax.hist(R, bins=bins, range=(0.0, _R_MAX), density=True,
                alpha=0.5, label="sampled", **kw)

        grid = np.linspace(0.0, _R_MAX, 2000)
        pdf = grid * self.model.sfr_disc(np.full_like(grid, T), grid).value
        ax.plot(grid, pdf / trapezoid(pdf, grid), lw=2,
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
        z = sampler.sample_height(n).to_value(U_LENGTH)
        hz = sampler.hz.to_value(U_LENGTH)
        limit = 5.0 * hz
        ax.hist(z, bins=bins, range=(-limit, limit), density=True,
                alpha=0.5, label="sampled", **kw)

        grid = np.linspace(-limit, limit, 1000)
        pdf = np.cosh(grid / hz) ** -2 / (2.0 * hz)
        ax.plot(grid, pdf, lw=2, label=r"sech$^2(z/h_z)$")

        ax.set_xlabel("z [kpc]")
        ax.set_ylabel("p(z)")
        ax.legend()
        return ax

    # -- the population ----------------------------------------------------

    def _density(self, ax, a, b, bins, extent, log_color, **kw):
        norm = LogNorm() if log_color else None
        counts, xe, ye = np.histogram2d(a, b, bins=bins, range=extent)
        mesh = ax.pcolormesh(xe, ye, counts.T, norm=norm, shading="auto", **kw)
        ax.figure.colorbar(mesh, ax=ax, label="systems / cell")
        ax.set_aspect("equal")
        return ax

    def face_on(self, T=None, n=200_000, xyz=None, ax=None, bins=300,
                span=_R_MAX, log_color=True, sun=True, **kw):
        """Galactic x-y density, viewed from the north Galactic pole."""
        ax = self._ax(ax)
        span = float(span.to_value(U_LENGTH)) if isinstance(span, u.Quantity) \
            else float(span)
        x, y, _ = self._xyz(T, n, xyz)
        self._density(ax, x, y, bins, [[-span, span], [-span, span]],
                      log_color, **kw)
        if sun:
            # The attached model's own Sun, so a sampler built with a
            # non-default r_sun marks the right spot.
            r_sun = getattr(self.model, "r_sun", None)
            r_sun = _R_SUN if r_sun is None else float(
                r_sun.to_value(U_LENGTH))
            ax.plot(0.0, r_sun, marker="*", ms=14, color="gold",
                    mec="k", mew=0.5, zorder=3, label="Sun")
            ax.legend(loc="upper right")
        ax.set_xlabel("x [kpc]")
        ax.set_ylabel("y [kpc]")
        return ax

    def edge_on(self, T=None, n=200_000, xyz=None, ax=None, bins=300,
                span=_R_MAX, z_span=2.0, log_color=True, **kw):
        """Galactic x-z density, viewed within the plane."""
        ax = self._ax(ax)
        span = float(span.to_value(U_LENGTH)) if isinstance(span, u.Quantity) \
            else float(span)
        z_span = float(z_span.to_value(U_LENGTH)) \
            if isinstance(z_span, u.Quantity) else float(z_span)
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
        lon, lat, _ = self._sky(T, n, xyz)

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
        ax.figure.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.12,
                           label="systems / cell")

        # Mollweide draws longitude labels on the equator, on top of the
        # Galactic plane. Use fewer of them, small, on a light background, so
        # they stay readable over the data.
        ticks = np.deg2rad([-120, -60, 0, 60, 120])
        ax.set_xticks(ticks)
        if galactic_orientation:
            ax.set_xticklabels([f"{int(round(np.rad2deg(-t))) % 360}°"
                                for t in ticks])
        for label in ax.get_xticklabels():
            label.set_fontsize("small")
            label.set_bbox({"facecolor": "white", "alpha": 0.7,
                            "edgecolor": "none", "pad": 1})
        ax.set_xlabel("Galactic longitude $l$", labelpad=8)
        ax.set_ylabel("Galactic latitude $b$")

        ax.grid(True, alpha=0.3)
        return ax

    def distance_distribution(self, T=None, n=200_000, xyz=None, ax=None,
                              bins=100, **kw):
        """Heliocentric distance histogram."""
        ax = self._ax(ax)
        _, _, dist = self._sky(T, n, xyz)
        ax.hist(dist, bins=bins, **kw)
        ax.set_xlabel("distance [kpc]")
        ax.set_ylabel("systems")
        return ax

    # -- one-call overview -------------------------------------------------

    def summary(self, T, n=200_000, figsize=(13, 10)):
        """Four-panel overview of a population born at time ``T``."""
        T = self._single_T(T)
        T_arr = np.repeat(T, n)
        xyz = tuple(c.to_value(U_LENGTH)
                    for c in self._sampler().sample_xyz(T_arr))

        fig, axes = plt.subplots(2, 2, figsize=figsize)
        self.face_on(xyz=xyz, ax=axes[0, 0])
        self.edge_on(xyz=xyz, ax=axes[0, 1])
        self.radial_distribution(T, n=min(n, 50_000), ax=axes[1, 0])
        self.distance_distribution(xyz=xyz, ax=axes[1, 1])
        fig.suptitle(f"Population born at {self._T_title(T)}")
        fig.tight_layout()
        return fig
