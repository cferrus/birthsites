# Plots

The plots need `matplotlib`. See [Installation](../README.md#install).

```python
import numpy as np
import astropy.units as u
import matplotlib.pyplot as plt
from birthsites import PositionSampler, SFHPlotter

sampler = PositionSampler(rng=np.random.default_rng(42))
plotter = SFHPlotter(sampler)

plotter.sfr_map()                     # SFR per unit area over T and R
plotter.total_sfr()                   # SFR against T, by component
plotter.radial_distribution(T=8000)   # sampled radii against the model
plotter.sky_map(T=8000)               # l and b on a Mollweide map
plotter.summary(T=8000)               # four-panel overview
```

Star formation rate per unit area against birth time `T` and radius `R`:

![SFR map](images/sfr_map.png)

Total, disc and bulge star formation rate against `T`. The dots are the table's nodes:

![Total SFR](images/total_sfr.png)

Radii sampled for systems born at `T = 8000` Myr (histogram) against the model's distribution (line):

![Radial distribution](images/radial_distribution.png)

Sky positions of systems born at `T = 8000` Myr, in Galactic coordinates:

![Sky map](images/sky_map.png)

The four-panel overview: face-on and edge-on views, the radial distribution and the distance from the Sun:

![Summary](images/summary.png)

Other plots are `cumulative_mass`, `height_distribution`, `face_on`, `edge_on` and `distance_distribution`. Each draws on an `ax` you pass, or a new one, and returns it, so plots fit into your own figures. To plot one large sample several times, draw it once and pass it as `xyz=`.

```python
m1 = sampler.rng.uniform(0.2, 1.2, 100_000)    # primary masses in Msun
m2 = sampler.rng.uniform(0.2, 1.2, 100_000)    # secondary masses in Msun
T_bin, _ = sampler.adaptive_grouping_sfh_sampling(m1, m2, dt_myr=10, verbose=False)
T = sampler.bin_to_T(T_bin, 10 * u.Myr)
xyz = sampler.sample_xyz(T)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
plotter.face_on(xyz=xyz, ax=axes[0])
plotter.edge_on(xyz=xyz, ax=axes[1])
```

Face-on (left) is the Galaxy seen from above the disc, in x and y, with the Sun marked. Edge-on (right) is the Galaxy seen from the side, in x and z, drawn to the same scale: the thin band is the disc and the bulge is the bump at the centre.

![Face-on and edge-on views](images/face_on_edge_on.png)

The images were made with `python docs/images/make_images.py`, which runs the examples above.
