# birthsites

Star formation history and birth positions for the Milky Way. Give a birth time `T` and get star formation rates or Galactic positions back, with `astropy` units.

The model is the star formation history of Boissier & Prantzos (1999) as tabulated by Nelemans et al. (2004). It gives the star formation rate per unit area over Galactocentric radius and time, plus a bulge. birthsites provides three tools.

- Lookups of star formation rates and stellar mass formed, in [Star formation history](star-formation-history.md)
- A sampler that spreads a population of systems over the history, in [Birth times for a population](star-formation-history.md#birth-times-for-a-population)
- A sampler that places each system in the Galaxy, in [Positions](positions.md)

## Quick start

```python
import numpy as np
import astropy.units as u
from birthsites import PositionSampler, SFHBase

sampler = PositionSampler(rng=np.random.default_rng(42))

# One system born 8 Gyr after the Galaxy formed
pos = sampler.sample_positions(8000)
x, y, z = pos.cartesian()        # kpc

# A million systems with random birth times
T = sampler.rng.uniform(12, 13583, 1_000_000)
pos = sampler.sample_positions(T)
l, b, d = pos.sky()              # deg, deg, kpc
R, phi, z = pos.cylindrical()    # kpc, rad, kpc
```

Every method accepts a single value or an array and returns an array, of length 1 for a single value.

New users should read [Basics](basics.md) next. It explains the birth time `T`, units and random numbers.
