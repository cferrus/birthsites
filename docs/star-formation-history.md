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

`adaptive_grouping_sfh_sampling` spreads a population over the history in proportion to the stellar mass formed. It gives each system a time bin without looking at its mass, so age and mass stay independent.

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

All three methods are unbiased in mass. They differ in how closely each bin's mass matches its target.

- `mass_balanced` (default) gives each bin the exact number of systems and spreads its members evenly through the mass range. It is the most accurate and costs one extra sort.
- `stratified` gives each bin the exact number of systems, chosen at random. It is the cheapest.
- `random` draws each system's bin independently, so bin counts fluctuate. Use it for a truly random realisation of the history.

The table below was measured on 1 Myr bins. `corr` is the correlation between bin and system mass, and `KS` compares the masses of systems born early and late. Both stay near zero, so the accuracy does not come from biasing masses.

| Systems | Method | Median per-bin error | Bins off by >1% | corr | KS |
|---|---|---|---|---|---|
| 500,000 | `random` | 12.891% | 95.6% | -0.0007 | 0.0023 |
| 500,000 | `stratified` | 4.503% | 87.6% | +0.0001 | 0.0020 |
| 500,000 | `mass_balanced` | 1.303% | 58.7% | +0.0001 | 0.0008 |
| 5,000,000 | `random` | 4.096% | 86.6% | +0.0003 | 0.0009 |
| 5,000,000 | `stratified` | 1.435% | 63.9% | +0.0003 | 0.0008 |
| 5,000,000 | `mass_balanced` | 0.137% | 0.3% | +0.0000 | 0.0001 |
| 50,000,000 | `random` | 1.263% | 58.9% | -0.0003 | 0.0004 |
| 50,000,000 | `stratified` | 0.449% | 16.5% | +0.0002 | 0.0005 |
| 50,000,000 | `mass_balanced` | 0.014% | 0.0% | +0.0000 | 0.0000 |

Below about one system per bin no method can match the targets, because a single binary outweighs a bin. Use wider bins for small populations.
