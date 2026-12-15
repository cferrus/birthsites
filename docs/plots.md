# Plots

The plots need `matplotlib`. See [Installation](.../README.md#install).

```python
import numpy as np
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

Other plots are `cumulative_mass`, `height_distribution`, `face_on`, `edge_on` and `distance_distribution`. Each draws on an `ax` you pass, or a new one, and returns it, so plots fit into your own figures. To plot one large sample several times, draw it once and pass it as `xyz=`.

```python
T = sampler.rng.uniform(0, 13583, 100_000)
xyz = sampler.sample_xyz(T)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
plotter.face_on(xyz=xyz, ax=axes[0])
plotter.edge_on(xyz=xyz, ax=axes[1])
```
