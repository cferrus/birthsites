"""Per-bin mass accuracy of the three birth-time schemes.

Measures how closely the stellar mass assigned to each 1 Myr birth-time bin
follows the star formation history, for a population of double-white-dwarf
progenitors: primary masses from a Kroupa-type IMF between 0.96 and 11 Msun,
a flat mass-ratio distribution, and half of the systems single.

    python scheme_accuracy.py            # 5e6 systems, a few seconds
    python scheme_accuracy.py 2e8        # the size used in the paper (~20 GB)
"""
import sys
import time

import numpy as np

from birthsites import SFHBase


def draw_masses(n, rng, lo=0.96, hi=11.0):
    """Primary and secondary masses in Msun; the secondary is 0 if single."""
    # dN/dm proportional to m^-2.2 below 1 Msun and m^-2.7 above it.
    below = (lo**-1.2 - 1.0) / 1.2
    above = (1.0 - hi**-1.7) / 1.7
    x = rng.random(n) * (below + above)
    m1 = np.where(
        x < below,
        (lo**-1.2 - 1.2 * np.minimum(x, below)) ** (-1 / 1.2),
        (1.0 - 1.7 * np.maximum(x - below, 0.0)) ** (-1 / 1.7),
    )
    m2 = m1 * rng.random(n) * (rng.random(n) < 0.5)
    return m1, m2


def main(n):
    sfh = SFHBase()
    m1, m2 = draw_masses(n, np.random.default_rng(1))
    formed = sfh.bin_masses(1.0).value
    target = formed * ((m1 + m2).sum() / formed.sum())
    print(f"{n:,} systems, {target.size:,} bins of 1 Myr")
    print(f"{'scheme':14s} {'mean err':>9s} {'median':>9s} {'bins >1%':>9s} {'time':>7s}")
    for method in ("random", "stratified", "mass_balanced"):
        t0 = time.perf_counter()
        _, mass = sfh.adaptive_grouping_sfh_sampling(
            m1, m2, verbose=False, method=method, rng=np.random.default_rng(2))
        err = np.abs(mass.value - target) / target
        print(f"{method:14s} {err.mean():9.4%} {np.median(err):9.4%} "
              f"{(err > 0.01).sum():9,d} {time.perf_counter() - t0:6.1f}s", flush=True)


if __name__ == "__main__":
    main(int(float(sys.argv[1])) if len(sys.argv) > 1 else 5_000_000)
