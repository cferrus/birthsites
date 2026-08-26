# birthsites

Milky Way star formation history and birth-position sampling. Pass a birth time, get SFRs or Galactic coordinates back — scalar or array, same length out.

Built on the spatially resolved star formation history of Boissier & Prantzos (1999) as tabulated by Nelemans et al. (2004): a star formation rate surface density on a grid of Galactocentric radius and time, plus the bulge/disc split. `birthsites` turns that table into two things — deterministic lookups, and a sampler that draws where in the Galaxy a system born at time `T` actually sits.

---

## Install

Not yet on PyPI. Install from the repository:

```shell
pip install git+https://github.com/cferrus/birthsites.git
```

Requires `numpy` and `scipy`. Plotting is optional:

```shell
pip install "birthsites[plotting] @ git+https://github.com/cferrus/birthsites.git"
```

For development, clone and install editable:

```shell
git clone https://github.com/cferrus/birthsites.git
cd birthsites
pip install -e ".[dev]"
```

---

## Quick start

```python
import numpy as np
from birthsites import PositionSampler

sampler = PositionSampler(seed=42)

# One system born 8 Gyr after the Galaxy formed.
x, y, z = sampler.sample_xyz(8000)

# A million systems, birth times drawn however you like.
T = sampler.rng.uniform(12, 13583, 1_000_000)
x, y, z = sampler.sample_xyz(T)
l, b, dist = sampler.sample_galactic(T)
```

Every public method takes a scalar or an array and returns arrays of `len(T)`. A scalar comes back as a length-1 array, so downstream code never has to branch on shape.

---

## The time convention

**This is the one thing to get right.** By default `T` counts *forward* from the birth of the Galaxy, in Myr:

| `T` | meaning | stars born there |
|---|---|---|
| `0` | Galaxy formation | **oldest** |
| `13583` | present day | **youngest** |

This is the reverse of stellar age and of lookback time. A system with `T = 13000` is 583 Myr old, not 13 Gyr old.

If your pipeline already indexes time the other way — counting backward from today, so that `T` *is* the age — flip the convention at construction and pass your values unmodified:

```python
sampler = PositionSampler(seed=42, T_descending=True)
x, y, z = sampler.sample_xyz(my_lookback_times)   # no conversion needed
```

The flag propagates everywhere: lookups, sampling, `age_at`, `T_from_age`, and the plotting axis labels. You pick a convention once and the package speaks it throughout.

To convert explicitly:

```python
sampler.age_at(13000)        # -> 583.0   (present-day age in Myr)
sampler.T_from_age(583)      # -> 13000.0 (birth time in Myr)
```

There is no disc star formation at `T = 0`; the first row of the table is zero. Sampling methods raise there rather than looping forever.

---

## What you can ask for

### SFH lookups — `SFHBase`

```python
from birthsites import SFHBase

sfh = SFHBase()

sfh.sfr_disc(T, R)          # disc SFR surface density [Msun/yr/kpc^2]
sfh.total_sfr(T)            # total SFR [Msun/yr]; also "disc" or "bulge"
sfh.bulge_fraction(T)       # bulge share of the total SFR
sfh.cumulative_mass(T)      # stellar mass formed up to T [Msun]
sfh.disc_norm(T)            # azimuthally integrated disc normalisation
```

`sfr_disc` broadcasts `R` against `T`: pass one radius for all times, or one radius per time.

### Position sampling — `PositionSampler`

```python
from birthsites import PositionSampler

sampler = PositionSampler(hz=0.2, bulge_sigma=0.5, seed=42)

sampler.in_bulge(T)         # boolean mask, bulge vs disc
sampler.sample_radius(T)    # disc Galactocentric radius [kpc]
sampler.sample_xyz(T)       # Galactocentric Cartesian (x, y, z) [kpc]
sampler.sample_galactic(T)  # heliocentric (l, b, distance) [deg, deg, kpc]
```

Systems are assigned to the bulge or the disc in proportion to their SFR contribution at `T`. Disc radii come from `p(R | T) ∝ R · Σ(R, T)` by vectorised rejection sampling; heights from a `sech²(z / h_z)` profile by inverse CDF; azimuths uniformly. The bulge is an isotropic Gaussian.

`to_galactic` is a static method, so you can convert coordinates you produced elsewhere:

```python
l, b, dist = PositionSampler.to_galactic(x, y, z)
```

The Sun sits at `(0, 8.5, -0.03)` kpc by default; both are keyword arguments.

### Plots — `SFHPlotter`

```python
from birthsites import SFHPlotter

plotter = SFHPlotter(sampler)

plotter.sfr_map()                    # SFR surface density over (T, R)
plotter.total_sfr()                  # SFR against time, by component
plotter.radial_distribution(T=8000)  # sampled radii vs the analytic PDF
plotter.height_distribution()        # sampled heights vs sech^2
plotter.face_on(T=8000)              # x-y density
plotter.edge_on(T=8000)              # x-z density
plotter.sky_map(T=8000)              # (l, b) on a Mollweide projection
plotter.summary(T=8000)              # four-panel overview
```

Every method draws onto an `ax` you supply (or makes one) and returns it — nothing calls `show()` or `savefig()`, so the plots compose into your own figures. Sampling plots accept a precomputed `xyz=` tuple so a large population is drawn once and reused across panels:

```python
xyz = sampler.sample_xyz(T)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
plotter.face_on(xyz=xyz, ax=axes[0])
plotter.edge_on(xyz=xyz, ax=axes[1])
```

`radial_distribution` and `height_distribution` overlay the sampled histogram on the analytic PDF — they are validation plots, and a wrong scale height or a broken envelope shows up immediately.

---

## Reproducibility

Seed at construction, or hand in a generator to share state with a wider pipeline:

```python
sampler = PositionSampler(seed=42)
sampler = PositionSampler(rng=my_existing_generator)
```

All randomness goes through `self.rng`; there is no module-level state and no use of the legacy `np.random` global stream. Two samplers with the same seed produce identical populations regardless of what else is running.

`balanced_z=True` (the default) forces exactly equal numbers of positive and negative disc heights rather than leaving the split to chance — useful when the vertical asymmetry of a finite sample would otherwise leak into a result.

---

## Model details and caveats

**Coordinates.** `x`, `y`, `z` are Galactocentric in kpc. The Sun is on the `+y` axis, so `l` increases toward `-x`. `sky_map` plots with `l` increasing leftward by default (`galactic_orientation=True`), matching the astronomical convention rather than matplotlib's.

**Disc scale height.** Defaults to `hz = 0.2` kpc, following Nelemans et al. (2004). Pass `hz=` to change it.

**Bulge.** An isotropic Gaussian of scale `bulge_sigma = 0.5` kpc. This is a deliberately crude stand-in — it carries no bar, no boxy/peanut structure, and no radial density gradient. If bulge morphology matters to your result, replace it.

**Radial range.** The table ends at 19 kpc; nothing is sampled beyond it.

**Interpolation.** Bilinear on the tabulated `(t, R)` grid via `scipy.interpolate.RegularGridInterpolator`, zero outside. The table's time nodes are unevenly spaced and coarse at late times — interpolating between them is smooth but not physically motivated at sub-node resolution.

**Rejection envelope.** `p(R | T) ∝ R · Σ(R, T)` is sampled against the per-node maximum of `R · Σ`, blended in time. Because `Σ` is linear in `t` between nodes, the blended maximum always dominates the true maximum, so the envelope is exact with no tuning factor. Acceptance is typically a few tens of percent; `max_tries` caps the loop.

---

## Citation

If you use this package, please cite it together with the papers the model comes from. `CITATION.cff` in this repository carries the machine-readable version, which GitHub's *Cite this repository* button will render for you.

- Boissier, S. & Prantzos, N. (1999), *MNRAS* **307**, 857 — the chemical and spectrophotometric evolution model the SFH is drawn from.
- Nelemans, G., Yungelson, L. R. & Portegies Zwart, S. F. (2004), *MNRAS* **349**, 181 — the tabulated SFH and Galactic distribution as implemented here.

The tables in `birthsites.data` are reproduced from those works; this package adds the Python interface, the sampler, and the diagnostics.

---

## Authors

Gijs Nelemans and C. Melize Ferrus.

---

## License

MIT.
