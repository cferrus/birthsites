# Plots

The plots need `matplotlib`. See [Installation](../README.md#install).

The plots that sample positions take `n`, the number of systems drawn (200,000 by default). The histograms and density maps take `bins`: a number for the histograms, the cells per axis for `face_on` and `edge_on` (300), and `(longitude, latitude)` cells for `sky_map` (`(360, 180)`). For example, `plotter.radial_distribution(T=8000, n=1_000_000, bins=200)`.

```python
import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt
from birthsites import PositionSampler, SFHPlotter

sampler = PositionSampler(rng=np.random.default_rng(42))
plotter = SFHPlotter(sampler)
```

Star formation rate per unit area against birth time `T` and radius `R`:

```python
plotter.sfr_map()
```

![SFR map](images/sfr_map.png)

Total, disc and bulge star formation rate against `T`. The dots are the table's nodes:

```python
plotter.total_sfr()
```

![Total SFR](images/total_sfr.png)

Radii sampled for systems born at `T = 8000` Myr (histogram) against the model's distribution (line):

```python
plotter.radial_distribution(T=8000)
```

![Radial distribution](images/radial_distribution.png)

Sky positions of systems born at `T = 8000` Myr, in Galactic coordinates on a Mollweide map:

```python
plotter.sky_map(T=8000)
```

![Sky map](images/sky_map.png)

A four-panel overview: face-on and edge-on views, the radial distribution and the distance from the Sun:

```python
plotter.summary(T=8000)
```

![Summary](images/summary.png)

Other plots are `cumulative_mass`, `height_distribution`, `face_on`, `edge_on` and `distance_distribution`. Each draws on an `ax` you pass, or a new one, and returns it, so plots fit into your own figures.

To plot one large sample several times, draw it once and pass it as `xyz=`.

```python
m1 = sampler.rng.uniform(0.2, 1.2, 100_000)    # primary masses in Msun
m2 = sampler.rng.uniform(0.2, 1.2, 100_000)    # secondary masses in Msun
T_bin, _ = sampler.adaptive_grouping_sfh_sampling(m1, m2, dt_myr=10, verbose=False)
T = sampler.bin_to_T(T_bin, 10 * u.Myr)
xyz = sampler.sample_xyz(T)
plotter.face_on(xyz=xyz)
```

Face-on is the Galaxy seen from above the disc, in x and y, with the Sun marked:

![Face-on view](images/face_on.png)

```python
fig, ax = plt.subplots(figsize=(12, 3))
plotter.edge_on(xyz=xyz, ax=ax)
```

Edge-on is the Galaxy seen from the side, in x and z, drawn to the same scale as x. The thin band is the disc and the bump at the centre is the bulge:

![Edge-on view](images/edge_on.png)
