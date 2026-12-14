# birthsites

Milky Way star formation history and birth-position sampling. Pass a birth time, get star formation rates or Galactic coordinates back — scalar or array, same length out, with `astropy` units attached.

Built on the spatially resolved star formation history of Boissier & Prantzos (1999) as tabulated by Nelemans et al. (2004): a star formation rate surface density on a grid of Galactocentric radius and time, plus the bulge/disc split. `birthsites` turns that table into three things — deterministic lookups, a birth-time sampler that spreads a population over the history, and a position sampler that draws where in the Galaxy a system born at time `T` actually sits.

---

## Install

Not yet on PyPI. Install from the repository:

```shell
pip install git+https://github.com/cferrus/birthsites.git
```

Requires `numpy`, `scipy` and `astropy`. Plotting is optional:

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
import astropy.units as u
from birthsites import PositionSampler

sampler = PositionSampler(rng=np.random.default_rng(42))

# One system born 8 Gyr after the Galaxy formed.
pos = sampler.sample_positions(8000)
x, y, z = pos.cartesian()                 # Quantities in kpc

# A million systems.
T = sampler.rng.uniform(12, 13583, 1_000_000)
pos = sampler.sample_positions(T)
l, b, dist = pos.sky()                    # deg, deg, kpc
R, phi, z = pos.cylindrical()             # kpc, rad, kpc
```

Every public method takes a scalar or an array and returns arrays of `len(T)`. A scalar comes back as a length-1 array, so downstream code never has to branch on shape.

---

## The time convention

**This is the one thing to get right.** `T` counts *forward* from the birth of the Galaxy:

| `T` | meaning | stars born there |
|---|---|---|
| `0` | Galaxy formation | **oldest** |
| `13583` Myr | present day | **youngest** |

This is the reverse of stellar age and of lookback time. A system with `T = 13000` Myr is 583 Myr old, not 13 Gyr old.

```python
sampler.age_at(13000)        # -> 583.0 Myr    (present-day age)
sampler.T_from_age(583)      # -> 13000.0 Myr  (birth time)
```

There is no disc star formation at `T = 0`; the first row of the table is zero. Sampling methods raise there rather than looping forever.

---

## Units

Two independent mechanisms, and it is worth keeping them apart.

**`time_unit` sets the working unit for `T`.** Set it once at construction and pass your values as they are — no manual conversion anywhere:

```python
sfh = SFHBase(time_unit="Gyr")
sfh.T_range          # -> [0., 13.583] Gyr
sfh.total_sfr(8.0)   # 8 Gyr after Galaxy formation
```

Accepted spellings are `"yr"`, `"kyr"`, `"Myr"` (default), `"Gyr"`, or any `astropy` time unit. It governs `T` **and the time in the rate denominator**: a `kyr` instance reports Msun/kyr. Masses stay in Msun and lengths in kpc regardless. Internals always work in Myr, matching the tabulated grid.

**Every public method returns a Quantity.** Inputs may be plain numbers — read in `time_unit` for times, kpc for lengths, radians for azimuths — or Quantities, in which case the unit the value carries wins and `time_unit` is ignored for that call:

```python
sfh.total_sfr(8000 * u.Myr)   # correct on a Gyr instance too
```

Use `.to_value(unit)` to get a bare array back. The instance also exposes `unit_time`, `unit_mass`, `unit_sfr`, `unit_sfr_lin` and `unit_sfr_surf` so plotting code can label axes without hardcoding.

---

## What you can ask for

### SFH lookups — `SFHBase`

```python
from birthsites import SFHBase

sfh = SFHBase()

sfh.sfr_disc(T, R)          # disc SFR surface density [Msun/time_unit/kpc^2]
sfh.total_sfr(T)            # total SFR; also "disc" or "bulge"
sfh.bulge_fraction(T)       # bulge share of the total SFR (dimensionless)
sfh.cumulative_mass(T)      # stellar mass formed up to T [Msun]
sfh.disc_norm(T, hz=...)    # disc volume normalisation [Msun kpc / time_unit]
sfh.sfr_max(T)              # rejection envelope, max(R*Sigma) [per kpc]
```

`sfr_disc` broadcasts `R` against `T`: pass one radius for all times, or one radius per time. Out-of-range `T` is clipped to the grid edges by default; pass `clip=False` to raise instead.

`bulge_fraction` is derived from the interpolated components rather than by interpolating the node-wise ratio, so `total_sfr(T) * bulge_fraction(T)` recovers `total_sfr(T, "bulge")` exactly.

`disc_norm` is `∫ R Σ(R,T) sech²(z/h_z) dR dz`, i.e. `2·h_z·∫ R Σ dR` — the denominator that turns `Σ(R,T)·sech²(z/h_z)` into a normalised 3-D disc density. It scales linearly with the scale height, defaulting to the sampler's own `hz` (and to 200 pc on a plain `SFHBase`, which carries no geometry). Pass `hz=` to override.

### Birth-time sampling — `SFHBase`

Spread a population of systems over the history in proportion to the SFR:

```python
T_bin, mass_per_bin = sfh.adaptive_grouping_sfh_sampling(m1, m2, dt_myr=1.0)
T = sfh.bin_to_T(T_bin, 1.0 * u.Myr)     # bin indices -> bin-midpoint birth times
```

The assignment is **mass-independent**: `m1` and `m2` are used only for per-bin mass bookkeeping and the tolerance report, never for the draw, so age and mass stay decoupled. The return value is a bin **index**, not a time — convert with `bin_to_T`, passing the same `dt` as a Quantity.

#### Choosing `method`

Three assignment schemes are available, all of them mass-unbiased. They differ only in how much avoidable sampling scatter is left in the per-bin mass:

- **`mass_balanced`** (default) — exact per-bin counts by largest remainder, and each bin's members spread evenly through the mass ranking with a random phase, so every bin sees the population's own mass distribution. Removes both the occupancy fluctuation and the membership lottery. It costs one extra sort: at 5×10⁷ systems that is 15 s and 3.6 GB against 4.9 s and 2.4 GB for `random` — negligible beside the population synthesis feeding it.
- **`stratified`** — exact per-bin counts, membership by uniform shuffle. Removes the occupancy fluctuation only, and is the cheapest of the three.
- **`random`** — an independent inverse-CDF draw per system. Bin occupancies fluctuate multinomially, so per-bin mass scatters as `1/√(systems per bin)`. Use it when you want a genuine stochastic realisation of the SFH rather than a representation of it.

Measured on the 1 Myr grid. `corr` is the Pearson correlation between assigned bin and system mass; `KS` compares the mass distributions of the early and late halves of the history. Both stay at zero throughout — the accuracy is not bought with bias:

| systems | method | median per-bin error | bins >1% | corr(bin, mass) | KS early/late |
|---:|---|---:|---:|---:|---:|
| 500,000 | `random` | 12.891% | 95.6% | -0.0007 | 0.0023 |
| 500,000 | `stratified` | 4.503% | 87.6% | +0.0001 | 0.0020 |
| 500,000 | `mass_balanced` | 1.303% | 58.7% | +0.0001 | 0.0008 |
| | | | | | |
| 5,000,000 | `random` | 4.096% | 86.6% | +0.0003 | 0.0009 |
| 5,000,000 | `stratified` | 1.435% | 63.9% | +0.0003 | 0.0008 |
| 5,000,000 | `mass_balanced` | 0.137% | 0.3% | +0.0000 | 0.0001 |
| | | | | | |
| 50,000,000 | `random` | 1.263% | 58.9% | -0.0003 | 0.0004 |
| 50,000,000 | `stratified` | 0.449% | 16.5% | +0.0002 | 0.0005 |
| 50,000,000 | `mass_balanced` | 0.014% | 0.0% | +0.0000 | 0.0000 |

The floor is discreteness, not the algorithm. Below roughly one system per bin no scheme can match a bin's target, because a single binary already outweighs it — at 50,000 systems (3.7 per bin) even `mass_balanced` only reaches ~12%. Widen `dt_myr` if you need per-bin accuracy at small population sizes.

Bins of width `dt` cover the whole tabulated history, Galaxy formation to the present day, with the width nudged so they tile it exactly. Each bin is weighted by the stellar mass formed in it, `bin_masses(dt)`, the exact integral of the SFR across the bin. `SFR_Granular(dt)` gives the SFR at the bin edges. `t_present` only sets the pivot for age conversions; it does not change the bins.

### Position sampling — `PositionSampler`

```python
from birthsites import PositionSampler

sampler = PositionSampler(hz=200 * u.pc, bulge_scale=0.5 * u.kpc)

sampler.in_bulge(T)          # boolean mask, bulge vs disc
sampler.sample_radius(T)     # disc Galactocentric radius [kpc]
sampler.sample_height(n)     # disc heights [kpc]   — takes a COUNT, not T
sampler.sample_azimuth(n)    # azimuths [rad]       — takes a COUNT, not T
sampler.sample_positions(T)  # -> Positions
```

Systems are assigned to the bulge or the disc in proportion to their SFR contribution at `T`. Disc radii come from `p(R | T) ∝ R · Σ(R, T)` by vectorised rejection sampling; heights from a `sech²(z / h_z)` profile by inverse CDF; azimuths uniformly. The bulge is spherical with `ρ(r) ∝ exp(-(r/a)²)`.

`sample_height` and `sample_azimuth` take a count rather than a `T` because neither profile has any time dependence in this model.

**Fixing components.** `sample_positions` accepts `R`, `phi`, `z` and `in_bulge`; anything left as `None` is drawn. These are galactocentric cylindrical, which is the model's natural parametrisation: the disc factorises into `p(R|T) p(phi) p(z)`, and the isotropic bulge factorises the same way. Because the three are independent, fixing any subset and drawing the rest is exact rather than an override that distorts the distribution.

```python
pos = sampler.sample_positions(T, z=0.0)             # everything in the plane
pos = sampler.sample_positions(T, phi=my_phi * u.deg)
```

Plain-number `phi` is read as **radians** — a bare array of degrees is silently misread, so wrap it as `my_phi * u.deg` and the conversion is handled. `z` may be given heliocentric via `z_frame="heliocentric"`, since that is a constant shift along the same axis. `R` and `phi` cannot: each heliocentric one mixes the galactocentric `R` and `phi`, so conditioning on one would need a joint draw the model does not factorise into.

### The result — `Positions`

`sample_positions` returns a `Positions` object holding galactocentric Cartesian internally. Every accessor is a deterministic transform of that, so one sample can be read out many ways without redrawing:

```python
pos.cartesian(frame)     # (x, y, z)      kpc
pos.cylindrical(frame)   # (R, phi, z)    kpc, rad, kpc
pos.spherical(frame)     # (r, lon, lat)  kpc, deg, deg
pos.sky()                # (l, b, dist)   deg, deg, kpc
pos.get(frame, system)   # any pair
pos.as_dict(frame, system)
```

`frame` is `"galactocentric"` (origin at the Galactic centre) or `"heliocentric"` (origin at the Sun, axes parallel). Heliocentric spherical is `(d, l, b)`, computed as in Nelemans et al.'s Galaxy model: `l` is measured from the direction of the Galactic centre, increases toward `-x` and is returned in `(-180°, 180°]`; `b` is positive for points above the Sun (larger `z`). This `l` runs opposite to the IAU Galactic longitude: the IAU value is `(-l) % 360`, and `b` already agrees. The model is symmetric, so the two give statistically identical skies, but convert before comparing with real positions, catalogues or `astropy`.

The bulge/disc mask travels with the coordinates it describes, so it can never drift out of sync:

```python
pos.bulge                # the bulge systems, as their own Positions
pos.disc                 # the disc systems
pos.in_bulge             # the raw boolean mask
pos.bulge_fraction       # realized fraction
pos[:1000]               # slicing carries the mask along
```

Note that `sampler.in_bulge(T)` makes an **independent** draw and will not agree with the mask inside a sampled population. Use `pos.bulge` / `pos.disc` to split a result; use `sampler.in_bulge(T)` when you want a mask on its own, for instance to fix the split across several draws by passing it back in as `in_bulge=`.

Two convenience wrappers exist for the common cases:

```python
x, y, z = sampler.sample_xyz(T)          # galactocentric Cartesian
l, b, d = sampler.sample_galactic(T)     # heliocentric sky
l, b, d = sampler.to_galactic(x, y, z)   # convert coordinates from elsewhere
```

### Plots — `SFHPlotter`

```python
from birthsites import SFHPlotter

plotter = SFHPlotter(sampler)

plotter.sfr_map()                    # SFR surface density over (T, R)
plotter.total_sfr()                  # SFR against time, by component
plotter.cumulative_mass()            # stellar mass formed up to T
plotter.radial_distribution(T=8000)  # sampled radii vs the analytic PDF
plotter.height_distribution()        # sampled heights vs sech^2
plotter.face_on(T=8000)              # x-y density
plotter.edge_on(T=8000)              # x-z density
plotter.sky_map(T=8000)              # (l, b) on a Mollweide projection
plotter.distance_distribution(T=8000)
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

Importing this module requires `matplotlib`; the top-level import is lazy, so `birthsites` itself does not depend on it.

---

## Models

Spatial conventions live in a registry, so the SFH is shared and only the placement of stars differs:

```python
from birthsites.sampling import MODELS
sampler.model, sampler.reference
```

| key | bulge scale `a` | `hz` | status |
|---|---|---|---|
| `nelemans04` | 0.5 kpc | 200 pc | default |
| `korol19` | — | — | placeholder; raises `NotImplementedError` unless you pass both explicitly |

`bulge_scale` is the `a` in `ρ(r) ∝ exp(-(r/a)²)`, **not** the Gaussian sigma. The per-axis standard deviation is `a / √2`, exposed separately as `sampler.bulge_sigma`; setting sigma to `a` directly would give a bulge √2 times too large.

---

## Reproducibility

Hand in a generator to control the stream or to share state with a wider pipeline:

```python
sampler = PositionSampler(rng=np.random.default_rng(42))
sampler = PositionSampler(rng=my_existing_generator)
```

All randomness goes through `self.rng`; there is no module-level state and no use of the legacy `np.random` global stream. Two samplers with the same generator seed produce identical populations regardless of what else is running.

Note that the **default is a fixed seed** (`default_rng(725)`), not fresh entropy — two default-constructed samplers give the same draws. That makes the default reproducible, but pass your own `rng` if you want independent populations.

---

## Model details and caveats

**Coordinates.** `x`, `y`, `z` are Galactocentric in kpc. The Sun sits at `(0, 8.5, -0.03)` kpc by default, i.e. 8.5 kpc from the centre and 30 pc below the plane, as in Nelemans, Yungelson & Portegies Zwart (2001, A&A 375, 890); both `r_sun` and `sun_height` are keyword arguments and are carried on the `Positions` object, so a converted sky position always uses the same Sun the sample was drawn with. `sky_map` plots with `l` increasing leftward by default (`galactic_orientation=True`), matching the astronomical convention rather than matplotlib's.

**Disc scale height.** Defaults to 200 pc, following Nelemans et al. (2004). Pass `hz=` to change it — as `0.2` (read as kpc) or `200 * u.pc`.

**Bulge.** A spherical Gaussian of scale `a = 0.5` kpc. This is a deliberately crude stand-in — it carries no bar, no boxy/peanut structure, and no radial density gradient. If bulge morphology matters to your result, replace it.

**Radial range.** The table ends at 19 kpc; nothing is sampled beyond it.

**Interpolation.** Bilinear on the tabulated `(t, R)` grid via `scipy.interpolate.RegularGridInterpolator`, zero outside. The table's time nodes are unevenly spaced and coarse at late times — interpolating between them is smooth but not physically motivated at sub-node resolution.

**Rejection envelope.** `p(R | T) ∝ R · Σ(R, T)` is sampled against the per-node maximum of `R · Σ`, blended in time. Because `Σ` is linear in `t` between nodes, the blended maximum always dominates the true maximum, so the envelope is exact with no tuning factor. Measured acceptance runs from ~12% in the early Galaxy to ~49% today, so a draw costs roughly 2–8 candidates per system; supplying `R` to `sample_positions` skips it entirely. `max_tries` caps the loop.

**Validation.** The sampled radial CDF matches the analytic `∝ R · Σ(R, T)` to better than 0.3% at every tabulated epoch, and the sampled height distribution reproduces the `sech²` standard deviation `h_z · π / √12` to four digits.

---

## Known issues

The per-bin tolerance report from `adaptive_grouping_sfh_sampling` is of limited use at the default 1 Myr resolution: with ~13,600 bins and only a handful of systems in each, Poisson scatter exceeds any sensible threshold and most bins are flagged whatever tolerance is set. Widen `dt_myr` before reading anything into it.

---

## Citation

If you use this package, please cite it together with the papers the model comes from. `CITATION.cff` in this repository carries the machine-readable version, which GitHub's *Cite this repository* button will render for you.

- Boissier, S. & Prantzos, N. (1999), *MNRAS* **307**, 857 — the chemical and spectrophotometric evolution model the SFH is drawn from.
- Nelemans, G., Yungelson, L. R. & Portegies Zwart, S. F. (2004), *MNRAS* **349**, 181 — the tabulated SFH and Galactic distribution as implemented here.

The tables in `birthsites.data` are reproduced from those works; this package adds the Python interface, the samplers, and the diagnostics.

---

## Authors

Gijs Nelemans and C. Melize Ferrus.

## License

BSD 3-Clause. See [`LICENSE`](LICENSE).
