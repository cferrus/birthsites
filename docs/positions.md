# Positions

## Sampling positions

```python
import numpy as np
import astropy.units as u
from birthsites import PositionSampler

sampler = PositionSampler(rng=np.random.default_rng(42))
T = sampler.rng.uniform(12, 13583, 100_000)

pos = sampler.sample_positions(T)
```

Each system goes to the bulge or the disc in proportion to their star formation rates at `T`. In the disc the radius follows `R Σ(R, T)`, the height follows `sech²(z / 200 pc)` and the azimuth is uniform. The bulge density follows `exp(-(r / 0.5 kpc)²)`.

You can fix any of `R`, `phi`, `z` and `in_bulge` and let the sampler draw the rest. The model treats them as independent, so fixing one does not distort the others.

```python
pos = sampler.sample_positions(T, z=0.0)             # all in the plane
pos = sampler.sample_positions(T, phi=30 * u.deg)    # plain numbers for phi are radians
```

`z` can also be given relative to the Sun with `z_frame="heliocentric"`.

## Reading positions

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

## Sky coordinates

The Sun sits at (x, y, z) = (0, 8.5, -0.03) kpc, 30 pc below the plane as in Nelemans, Yungelson & Portegies Zwart (2001, A&A 375, 890). Change it with `r_sun` and `sun_height`.

Galactic longitude `l` and latitude `b` are computed as in Nelemans et al.'s code. `l` is measured from the direction of the Galactic centre, increases toward negative x and lies between -180° and 180°. `b` is positive for points above the Sun (larger z).

This `l` runs opposite to the IAU Galactic longitude. The IAU value is `(-l) % 360`, and `b` already matches. For this symmetric model both give statistically identical skies, but convert `l` before comparing with real catalogues or `astropy`.
