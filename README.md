# birthsites

Star formation history and birth positions for the Milky Way. Give a birth time `T` and get star formation rates or Galactic positions back, with `astropy` units.

The model is the star formation history of Boissier & Prantzos (1999) as tabulated by Nelemans et al. (2004). It gives the star formation rate per unit area over Galactocentric radius and time, plus a bulge. birthsites provides three tools.

- Lookups of star formation rates and stellar mass formed
- A sampler that spreads a population of systems over the history
- A sampler that places each system in the Galaxy

## Install

birthsites is not on PyPI yet. Install it from GitHub.

```shell
pip install git+https://github.com/cferrus/birthsites.git
```

It needs `numpy`, `scipy` and `astropy`. The plotting tools also need `matplotlib`, which the `plotting` extra installs.

```shell
pip install "birthsites[plotting] @ git+https://github.com/cferrus/birthsites.git"
```

For development, clone the repository and install it in editable mode with the test tools.

```shell
git clone https://github.com/cferrus/birthsites.git
cd birthsites
pip install -e ".[dev]"
```

## Quick start

```python
import numpy as np
from birthsites import PositionSampler

sampler = PositionSampler(rng=np.random.default_rng(42))

# One system born 8 Gyr after the Galaxy formed
pos = sampler.sample_positions(8000)
x, y, z = pos.cartesian()        # kpc
print(x, y, z)
# [0.9266472] kpc [-13.21754998] kpc [0.36894089] kpc

# A million systems with random birth times. There is no star formation
# at T = 0, so start at the table's first non-zero time, 12 Myr.
T = sampler.rng.uniform(12, 13583, 1_000_000)
pos = sampler.sample_positions(T)
l, b, d = pos.sky()              # deg, deg, kpc
R, phi, z = pos.cylindrical()    # kpc, rad, kpc
print(l[:3], b[:3], d[:3])
# [-178.784296  6.94619792  54.87363347] deg [-0.1735132  1.14192263  -0.98690094] deg
# [5.14749127  13.32063943  9.29280039] kpc
print(R[:3], phi[:3], z[:3])
# [13.646746  4.98746933  8.22779328] kpc [1.56279353  -1.89962817  2.74820337] rad
# [-0.04558852  0.23546689  -0.19005751] kpc
```

The outputs above are from NumPy 2.x; the last digits may differ between versions.

Every method accepts a single value or an array and returns an array, of length 1 for a single value.

## Random numbers

birthsites is seeded by default. An object created without `rng` starts from the fixed seed 725, so each run of a script gives the same results. Pass your own generator to change this.

```python
sampler = PositionSampler(rng=np.random.default_rng(1234))   # a different fixed seed
sampler = PositionSampler(rng=np.random.default_rng())       # new draws every run
```

## Birth time `T`

`T` is the time since the Galaxy formed, in Myr by default. It counts forward, so it is the reverse of a star's age.

| `T` | Meaning |
|---|---|
| 0 | Galaxy formation, oldest stars |
| 13583 Myr | Present day, youngest stars |

A system with `T = 13000` Myr is 583 Myr old.

```python
sampler.age_at(13000)      # 583 Myr old
sampler.T_from_age(583)    # born at T = 13000 Myr
```

No disc stars form at `T = 0`, so a system placed in the disc at that time raises an error.

## Units

Choose the time unit once, when you create an object. Plain numbers for `T` are then read in that unit, and a value with units keeps its own unit.

```python
sfh = SFHBase(time_unit="Gyr")
sfh.total_sfr(8.0)            # 8 Gyr after Galaxy formation
sfh.total_sfr(8000 * u.Myr)   # the same
```

`time_unit` accepts `"yr"`, `"kyr"`, `"Myr"` (default), `"Gyr"` or any `astropy` time unit. Rates use it too, so a `"kyr"` object reports Msun/kyr. Masses are always in Msun and lengths in kpc. Plain numbers are read as kpc for radii and radians for azimuths.

Every method returns an `astropy` Quantity. Use `.to_value(unit)` to get plain numbers.

## Star formation history

```python
sfh = SFHBase()
T = np.array([1000.0, 8000.0, 13000.0])

sfh.sfr_disc(T, 8.0)       # disc SFR per unit area at R = 8 kpc
sfh.total_sfr(T)           # total SFR, or pass "disc" or "bulge"
sfh.bulge_fraction(T)      # bulge share of the total SFR
sfh.cumulative_mass(T)     # stellar mass formed up to T
sfh.disc_norm(T)           # disc volume normalisation, scale height 200 pc by default
```

`T` outside 0 to 13583 Myr is clipped to the nearest end. Pass `clip=False` when creating the object to raise an error instead.

## Birth times for a population

`adaptive_grouping_sfh_sampling` spreads a population over the history in proportion to the stellar mass formed. It gives each system a time bin without looking at its mass, so age and mass stay independent.

```python
m1 = np.full(100_000, 0.6)    # primary masses in Msun
m2 = np.full(100_000, 0.6)    # secondary masses in Msun
T_bin, mass_per_bin = sfh.adaptive_grouping_sfh_sampling(m1, m2, dt_myr=10, verbose=False)
T = sfh.bin_to_T(T_bin, 10 * u.Myr)    # time at the middle of each system's bin
```

The bins cover the whole history, with their width adjusted slightly so they fit exactly. `bin_masses(dt)` gives the stellar mass formed in each bin.

With `verbose=True` the function reports bins whose mass misses its target by more than `tolerance`. At 1 Myr bins most bins hold only a few systems, so most are flagged whatever the tolerance. Use wider bins before relying on the report.

### Choosing `method`

All three methods are unbiased in mass. They differ in how closely each bin's mass matches its target.

- `mass_balanced` (default) gives each bin the exact number of systems and spreads its members evenly through the mass range. It is the most accurate and costs one extra sort.
- `stratified` gives each bin the exact number of systems, chosen at random. It is the cheapest.
- `random` draws each system's bin independently, so bin counts fluctuate. Use it for a truly random realisation of the history.

The table below was measured on 1 Myr bins. `corr` is the correlation between bin and system mass, and `KS` compares the masses of systems born early and late. Both stay near zero, so the accuracy does not come from biasing masses.

| Systems | Method | Median per-bin error | Bins off by >1% | corr | KS |
|---|---|---|---|---|---|
| 500,000 | `random` | 12.891% | 95.6% | -0.0007 | 0.0023 |
| 500,000 | `stratified` | 4.503% | 87.6% | +0.0001 | 0.0020 |
| 500,000 | `mass_balanced` | 1.303% | 58.7% | +0.0001 | 0.0008 |
| 5,000,000 | `random` | 4.096% | 86.6% | +0.0003 | 0.0009 |
| 5,000,000 | `stratified` | 1.435% | 63.9% | +0.0003 | 0.0008 |
| 5,000,000 | `mass_balanced` | 0.137% | 0.3% | +0.0000 | 0.0001 |
| 50,000,000 | `random` | 1.263% | 58.9% | -0.0003 | 0.0004 |
| 50,000,000 | `stratified` | 0.449% | 16.5% | +0.0002 | 0.0005 |
| 50,000,000 | `mass_balanced` | 0.014% | 0.0% | +0.0000 | 0.0000 |

Below about one system per bin no method can match the targets, because a single binary outweighs a bin. Use wider bins for small populations.

## Positions

```python
pos = sampler.sample_positions(T)
```

Each system goes to the bulge or the disc in proportion to their star formation rates at `T`. In the disc the radius follows `R Σ(R, T)`, the height follows `sech²(z / 200 pc)` and the azimuth is uniform. The bulge density follows `exp(-(r / 0.5 kpc)²)`.

You can fix any of `R`, `phi`, `z` and `in_bulge` and let the sampler draw the rest. The model treats them as independent, so fixing one does not distort the others.

```python
pos = sampler.sample_positions(T, z=0.0)             # all in the plane
pos = sampler.sample_positions(T, phi=30 * u.deg)    # plain numbers for phi are radians
```

`z` can also be given relative to the Sun with `z_frame="heliocentric"`.

### Reading positions

A `Positions` object stores Galactocentric x, y and z and converts them on request, so one sample can be read in any form.

```python
pos.cartesian()                  # x, y, z in kpc
pos.cylindrical()                # R, phi, z
pos.spherical("heliocentric")    # d, l, b
pos.sky()                        # l, b, d
pos.bulge, pos.disc              # the bulge or disc systems, as Positions
pos[:1000]                       # slicing keeps track of bulge and disc
```

Each method takes `"galactocentric"` (the default) or `"heliocentric"`. Use `pos.bulge` and `pos.disc` to split a sample. `sampler.in_bulge(T)` makes a new, independent draw.

Three shortcuts skip the `Positions` object.

```python
x, y, z = sampler.sample_xyz(T)
l, b, d = sampler.sample_galactic(T)
l, b, d = sampler.to_galactic(x, y, z)    # also works for positions from elsewhere
```

### Sky coordinates

The Sun sits at (x, y, z) = (0, 8.5, -0.03) kpc, 30 pc below the plane as in Nelemans, Yungelson & Portegies Zwart (2001, A&A 375, 890). Change it with `r_sun` and `sun_height`.

Galactic longitude `l` and latitude `b` are computed as in Nelemans et al.'s code. `l` is measured from the direction of the Galactic centre, increases toward negative x and lies between -180° and 180°. `b` is positive for points above the Sun (larger z).

This `l` runs opposite to the IAU Galactic longitude. The IAU value is `(-l) % 360`, and `b` already matches. For this symmetric model both give statistically identical skies, but convert `l` before comparing with real catalogues or `astropy`.

## Plots

```python
import matplotlib.pyplot as plt
from birthsites import SFHPlotter

plotter = SFHPlotter(sampler)
plotter.sfr_map()                     # SFR per unit area over T and R
plotter.total_sfr()                   # SFR against T, by component
plotter.radial_distribution(T=8000)   # sampled radii against the model
plotter.sky_map(T=8000)               # l and b on a Mollweide map
plotter.summary(T=8000)               # four-panel overview
```

Other plots are `cumulative_mass`, `height_distribution`, `face_on`, `edge_on` and `distance_distribution`. Each draws on an `ax` you pass, or a new one, and returns it, so plots fit into your own figures. To plot one large sample several times, draw it once and pass it as `xyz=`.

```python
xyz = sampler.sample_xyz(T)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
plotter.face_on(xyz=xyz, ax=axes[0])
plotter.edge_on(xyz=xyz, ax=axes[1])
```

## Models

The Galaxy's geometry comes from a model registry, `birthsites.sampling.MODELS`. All models share the star formation history.

| Model | Bulge scale `a` | Disc scale height | Status |
|---|---|---|---|
| `nelemans04` | 0.5 kpc | 200 pc | Default |
| `korol19` | Not set | Not set | Placeholder, needs `bulge_scale` and `hz` |

`bulge_scale` is the `a` in `exp(-(r/a)²)`, not the Gaussian sigma. The sigma along each axis is `a / √2`, available as `sampler.bulge_sigma`.

## Limitations

- The bulge is a simple spherical Gaussian with no bar.
- Nothing is placed beyond 19 kpc, where the table ends.
- Values between table points are interpolated linearly in `T` and `R`, and the time grid is coarse at late times.

## Validation

The sampled radii match the model's radial distribution to better than 0.3% at every tabulated time. The sampled heights match the width of the `sech²` profile to four digits. The tests run on every pull request, on the oldest supported and the newest versions of Python and the dependencies.

## Citation

If you use birthsites, please cite it along with the papers its model comes from. GitHub's "Cite this repository" button gives the citation from `CITATION.cff`.

- Boissier, S. & Prantzos, N. (1999), *MNRAS* **307**, 857. The star formation history model.
- Nelemans, G., Yungelson, L. R. & Portegies Zwart, S. F. (2004), *MNRAS* **349**, 181. The tabulated history and Galactic model used here.

## Authors

C. Melize Ferrus and Gijs Nelemans.

## License

BSD 3-Clause. See [`LICENSE`](LICENSE).
