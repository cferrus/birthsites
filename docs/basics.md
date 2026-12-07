# Basics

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

## Reproducibility

All randomness comes from the object's `rng`. Pass a seeded generator to make results repeatable.

```python
sampler = PositionSampler(rng=np.random.default_rng(42))
```

Without `rng`, every object starts from the same fixed seed, so two default objects give identical draws. Pass your own generator if you need independent samples.
