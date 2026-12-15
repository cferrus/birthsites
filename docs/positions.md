# Positions

## Sampling positions

```python
import numpy as np
import astropy.units as u
from birthsites import PositionSampler

sampler = PositionSampler(rng=np.random.default_rng(42))

# Birth times for 100,000 binaries, following the star formation history
m1 = sampler.rng.uniform(0.2, 1.2, 100_000)    # primary masses in Msun
m2 = sampler.rng.uniform(0.2, 1.2, 100_000)    # secondary masses in Msun
T_bin, _ = sampler.adaptive_grouping_sfh_sampling(m1, m2, dt_myr=10, verbose=False)
T = sampler.bin_to_T(T_bin, 10 * u.Myr)

pos = sampler.sample_positions(T)
print(len(pos), pos.bulge_fraction)    # systems, and the share placed in the bulge
# 100000 0.28396
```

How each system is placed depends on the model. See [The model](model.md#nelemans04).

You can fix any of `R`, `phi`, `z` and `in_bulge` and let the sampler draw the rest. The model treats them as independent, so fixing one does not distort the others.

```python
in_plane = sampler.sample_positions(T, z=0.0)              # all in the plane
print(in_plane.cartesian()[2][:3])
# [0. 0. 0.] kpc
fixed_phi = sampler.sample_positions(T, phi=30 * u.deg)    # plain numbers for phi are radians
print(fixed_phi.cylindrical()[1][:3])
# [0.52359878 0.52359878 0.52359878] rad
```

`z` can also be given relative to the Sun with `z_frame="heliocentric"`.

## Reading positions

A `Positions` object stores Galactocentric x, y and z and converts them on request, so one sample can be read in any form.

```python
x, y, z = pos.cartesian()                  # kpc
print(x[:3], y[:3], z[:3])
# [ 1.14568822  2.52813137 10.89892297] kpc [-2.54285626 -2.6208465  -2.0828193 ] kpc [ 0.14072863  0.31054842 -0.05233514] kpc
R, phi, z = pos.cylindrical()              # kpc, rad, kpc
print(R[:3], phi[:3], z[:3])
# [ 2.78903558  3.64146737 11.09615511] kpc [-1.1474837  -0.80340273 -0.18882651] rad [ 0.14072863  0.31054842 -0.05233514] kpc
d, l, b = pos.spherical("heliocentric")    # kpc, deg, deg
print(d[:3], l[:3], b[:3])
# [11.103442   11.40967346 15.1915465 ] kpc [ -5.9232034  -12.80753004 -45.84304612] deg [ 0.8810255   1.71038071 -0.08423829] deg
l, b, d = pos.sky()                        # the same, in sky-map order
print(l[:3], b[:3], d[:3])
# [ -5.9232034  -12.80753004 -45.84304612] deg [ 0.8810255   1.71038071 -0.08423829] deg [11.103442   11.40967346 15.1915465 ] kpc
print(len(pos.bulge), len(pos.disc))       # the bulge or disc systems, as Positions
# 28396 71604
print(len(pos[:1000]))                     # slicing keeps track of bulge and disc
# 1000
```

Each method takes `"galactocentric"` (the default) or `"heliocentric"`. Use `pos.bulge` and `pos.disc` to split a sample. `sampler.in_bulge(T)` makes a new, independent draw.

Three shortcuts skip the `Positions` object.

```python
x, y, z = sampler.sample_xyz(T)           # a new draw, in kpc
print(x[:3], y[:3], z[:3])
# [ 6.32466461 -3.2858055   3.70742347] kpc [-2.64279802 -2.34274565 -7.0349915 ] kpc [ 0.30525857 -0.06926614  0.02113794] kpc
l, b, d = sampler.sample_galactic(T)      # another new draw
print(l[:3], b[:3], d[:3])
# [18.47222197 15.64159391 27.70225682] deg [-0.08660965 -3.54699986 -0.91008752] deg [ 8.75688107  7.69798212 11.29399963] kpc
l, b, d = sampler.to_galactic(x, y, z)    # also works for positions from elsewhere
print(l[:3], b[:3], d[:3])
# [-29.5792926   16.85900374 -13.42256642] deg [ 1.49887479 -0.19857358  0.18345322] deg [12.81700934 11.32974814 15.97133572] kpc
```

## Sky coordinates

The Sun sits at (x, y, z) = (0, 8.5, -0.03) kpc, 30 pc below the plane as in [Nelemans, Yungelson & Portegies Zwart (2001, A&A 375, 890)](https://doi.org/10.1051/0004-6361:20010683). Change it with `r_sun` and `sun_height`.

Galactic longitude `l` and latitude `b` are computed as in Nelemans et al.'s code. `l` is measured from the direction of the Galactic centre, increases toward negative x and lies between -180° and 180°. `b` is positive for points above the Sun (larger z).

This `l` runs opposite to the IAU Galactic longitude. The IAU value is `(-l) % 360`, and `b` already matches. For this symmetric model both give statistically identical skies, but convert `l` before comparing with real catalogues or `astropy`.
