# Conventions

## Birth time `T`

`T` is the time since the Galaxy formed, in Myr by default. It counts forward, so it is the reverse of a star's age.

| `T` | Meaning |
|---|---|
| 0 | Galaxy formation, oldest stars |
| 13583 Myr | Present day, youngest stars |

A system with `T = 13000` Myr is 583 Myr old.

```python
import numpy as np
import astropy.units as u
from birthsites import PositionSampler, SFHBase

sampler = PositionSampler()
print(sampler.age_at(13000))      # age of a system born at T = 13000 Myr
# 583.0 Myr
print(sampler.T_from_age(583))    # birth time of a system 583 Myr old
# 13000.0 Myr
```

The tabulated star formation history has no disc star formation at `T = 0`, so a system placed in the disc at that time raises an error. For the range of `T` the history covers, and what happens outside it, see [Star formation history](star-formation-history.md#lookups). Other star formation histories exist and could be added in the future.

## Units

Choose the time unit once, when you create an object. Plain numbers for `T` are then read in that unit, and a value with units keeps its own unit.

```python
sfh = SFHBase(time_unit="Gyr")
print(sfh.total_sfr(8.0))            # 8 Gyr after Galaxy formation
# [3.57107439e+09] solMass / Gyr
print(sfh.total_sfr(8000 * u.Myr))   # the same
# [3.57107439e+09] solMass / Gyr
```

`time_unit` accepts `"yr"`, `"kyr"`, `"Myr"` (default), `"Gyr"` or any `astropy` time unit. Rates use it too, so a `"kyr"` object reports Msun/kyr. Masses are always in Msun and lengths in kpc. Plain numbers are read as kpc for radii and radians for azimuths.

Every method returns an `astropy` Quantity. Use `.to_value(unit)` to get plain numbers.

## Random numbers

birthsites is seeded by default. An object created without `rng` starts from the fixed seed 725. Each run of a script then gives the same results, and two default objects give identical draws.

Pass your own generator to change this.

```python
sampler = PositionSampler(rng=np.random.default_rng(1234))   # a different fixed seed
sampler = PositionSampler(rng=np.random.default_rng())       # new draws every run
```

To keep several objects independent of each other, give them one shared generator. Each object then continues the same stream instead of repeating it.

```python
rng = np.random.default_rng(1234)
sfh = SFHBase(rng=rng)
sampler = PositionSampler(rng=rng)
```
