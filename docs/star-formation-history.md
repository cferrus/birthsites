# Star formation history

## Lookups

```python
import numpy as np
import astropy.units as u
from birthsites import SFHBase

sfh = SFHBase()
T = np.array([1000.0, 8000.0, 13000.0])

print(sfh.sfr_disc(T, 8.0))       # disc SFR per unit area at R = 8 kpc
# [1536.14342857 4958.95829735 3381.9866381 ] solMass / (Myr kpc2)
print(sfh.total_sfr(T))           # total SFR, or pass "disc" or "bulge"
# [15559981.42857143  3571074.38679827  1992921.36423841] solMass / Myr
print(sfh.bulge_fraction(T))      # bulge share of the total SFR
# [0.42796434 0.13360807 0.09504274]
print(sfh.cumulative_mass(T))     # stellar mass formed up to T
# [1.28383758e+10 6.72906620e+10 8.05238233e+10] solMass
print(sfh.disc_norm(T))           # disc volume normalisation, scale height 200 pc by default
# [602636.151527   201464.41487036 116976.0477327 ] kpc solMass / Myr
```

`T` outside 0 to 13583 Myr is clipped to the nearest end. Pass `clip=False` when creating the object to raise an error instead.

## Birth times for a population

`adaptive_grouping_sfh_sampling` spreads a population over the history in proportion to the stellar mass formed. It gives each system a time bin and the age and mass are independent.

```python
m1 = np.full(100_000, 0.6)    # primary masses in Msun
m2 = np.full(100_000, 0.6)    # secondary masses in Msun
T_bin, mass_per_bin = sfh.adaptive_grouping_sfh_sampling(m1, m2, dt_myr=10, verbose=False)
T = sfh.bin_to_T(T_bin, 10 * u.Myr)    # time at the middle of each system's bin
print(T[:3])
# [1605.35456554  745.16458027 2845.62849779] Myr
```

The bins cover the whole history, with their width adjusted slightly so they fit exactly. `bin_masses(dt)` gives the stellar mass formed in each bin.

With `verbose=True` the function reports bins whose mass misses its target by more than `tolerance`. At 1 Myr bins most bins hold only a few systems, so most are flagged whatever the tolerance. Use wider bins before relying on the report.

Currently, there are known issues with the tolerance when using per-bin arrays. See [issue #10](https://github.com/cferrus/birthsites/issues/10) for details.

## Choosing `method`

All three methods are unbiased in mass. They differ in how they divvy up the systems across the birth-time bins.

- `mass_balanced` (default) gives each bin the exact number of systems, which will be the same no matter the seed, and spreads its members evenly through the mass range. 
- `stratified` assigns the number of systems in each bin based on the CDF (rounding to the nearest whole number), then mass-agnostically chooses which systems go into the bins. If the mass of all systems in the population is the same, this hits the target for each bin in the cheapest way, computationally. 
- `random` draws each system's bin independently, so bin counts vary from run to run. Use it for a truly random realization of the history. If you're going to upscale (where you have a % of all the systems and then multiply effects by a factor to align with real Galactic population), expect larger scatter artifacts than the Poisson distribution scatter for the whole population would yield.

Below about one system per bin no method can match the targets, because a single binary outweighs a bin. Use wider bins for small populations.

## Warnings

- `adaptive_grouping_sfh_sampling` is built under the assumption that your IMF is not dependent on time or metallicity. If the probability for your mass function has one of those dependencies, your case is not supported yet. Please continue to monitor this package, as this is expected to be handled in the future. 

- If you need to chunk the population, use more systems per chunk to reduce error. If you have few systems, use `random` instead to minimize errors. Effects of too few systems when using `mass_balanced` or `stratified` can be found below:

| Chunks | Systems per chunk | Largest per-bin error (systems) | Median per-bin error | Bins off by more than 1% | Systems in the wrong bin |
|---|---|---|---|---|---|
| 1 | 50,000,000 | 0.5 | 0.007% | 1 | 0.003% |
| 10 | 5,000,000 | 5 | 0.07% | 8 | 0.03% |
| 100 | 500,000 | 50 | 0.7% | 5,398 | 0.3% |
| 1,000 | 50,000 | 536 | 8% | 12,717 | 3.6% |

50,000,000 systems in equal chunks, 1 Myr bins (13,583 bins, about 2,640 systems expected per bin). `random` is not affected by chunking.
