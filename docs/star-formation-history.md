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

All three methods are unbiased in mass. They differ in how they divide the systems among the birth-time bins.

- `mass_balanced` (default) gives each bin the same number of systems as `stratified`, which is the same no matter the seed, and spreads its members evenly through the mass range.
- `stratified` assigns the number of systems in each bin in proportion to the mass the history forms in it (rounding to the nearest whole number), then mass-agnostically chooses which systems go into the bins. If all systems in the population have the same mass, this hits the target for each bin.
- `random` draws each system's bin independently, so bin counts vary from run to run. Use it for a truly random realization of the history. If you're going to upscale (simulate a fraction of the real systems and scale the results up to the whole Galaxy), expect larger scatter than the Poisson scatter of the real population.

Below about one system per bin no method can match the targets, because a single binary outweighs a bin. Use wider bins for small populations.

## Warnings

- `adaptive_grouping_sfh_sampling` is built under the assumption that the mass distribution of your systems (IMF, binary fraction, mass ratios and any selection you apply) does not depend on time or metallicity. If yours has one of those dependencies, your case is not supported yet. Support is planned for a future release.

- If you need to split the population into chunks, use as few, large chunks as you can. With `mass_balanced` or `stratified`, each chunk is rounded separately and the errors add up, so they grow with the number of chunks. `random` is not affected by chunking but has its own Poisson scatter, so past some number of chunks it becomes the better choice. For the table below, `random` has the smaller error in 2% of the bins at 50 chunks, about half of them at 170 chunks (fewer than about 290,000 systems per chunk), 77% at 320 and 87% at 600. The crossover grows with the square root of the population size: with 1 Myr bins it is about 50 chunks for 5 × 10⁶ systems, 170 for 5 × 10⁷ and 550 for 5 × 10⁸. Effects of too many chunks:

| Chunks | Systems per chunk | Largest per-bin error (systems) | Median per-bin error | Bins off by more than 1% | Systems in the wrong bin |
|---|---|---|---|---|---|
| 1 | 50,000,000 | 0.5 | 0.007% | 1 | 0.003% |
| 10 | 5,000,000 | 5 | 0.07% | 8 | 0.03% |
| 100 | 500,000 | 50 | 0.7% | 5,398 | 0.3% |
| 170 | 294,117 | 85 | 1.3% | 7,794 | 0.6% |
| 1,000 | 50,000 | 536 | 8% | 12,717 | 3.6% |
| `random`, any | any | 330 | 1.2% | 7,800 | 0.6% |

50,000,000 systems in equal chunks, 1 Myr bins (13,583 bins, expecting from 18 to 9,537 systems each, following the SFR). The `random` row is the mean of 20 runs. By the largest per-bin error instead, `random` only wins past about 670 chunks here.
