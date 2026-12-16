"""Statistical tests of the position sampler and the birth-time schemes.

Everything is seeded, so the results do not change from run to run.
"""

import astropy.units as u
import numpy as np
import pytest

from birthsites import PositionSampler, SFHBase
from birthsites.data import SFR_t

NODES = SFR_t.to_value(u.Myr)
NODES = NODES[NODES > 0]            # no disc star formation at T = 0


def ks_limit(n):
    """Largest CDF deviation expected from n draws (chance of ~1e-5)."""
    return 2.5 / np.sqrt(n)


@pytest.mark.parametrize("T", NODES)
def test_radii_follow_the_tabulated_profile(T):
    n = 200_000
    sampler = PositionSampler(rng=np.random.default_rng(11))
    R = np.sort(sampler.sample_radius(np.full(n, T)).to_value(u.kpc))

    grid = np.linspace(0.0, 19.0, 20_001)
    density = grid * sampler.sfr_disc(np.full(grid.size, T), grid).value
    cdf = np.concatenate(([0.0], np.cumsum(density[1:] + density[:-1])))
    expected = np.interp(R, grid, cdf / cdf[-1])

    deviation = np.abs(np.arange(1, n + 1) / n - expected).max()
    assert deviation < ks_limit(n)


def test_heights_follow_sech2():
    n = 1_000_000
    sampler = PositionSampler(rng=np.random.default_rng(12))
    z = np.sort(sampler.sample_height(n).to_value(u.kpc))
    hz = sampler.hz.to_value(u.kpc)

    expected = 0.5 * (1.0 + np.tanh(z / hz))
    assert np.abs(np.arange(1, n + 1) / n - expected).max() < ks_limit(n)
    np.testing.assert_allclose(z.std(), hz * np.pi / np.sqrt(12), rtol=5e-3)


@pytest.fixture(scope="module")
def population():
    """Masses with a long tail, half of the systems single."""
    rng = np.random.default_rng(13)
    n = 1_000_000
    m1 = (1.0 - rng.random(n) * (1.0 - 11.0**-1.7)) ** (-1 / 1.7)
    return m1, m1 * rng.random(n) * (rng.random(n) < 0.5)


def assign(population, method, dt=10.0):
    sfh = SFHBase()
    T, mass = sfh.adaptive_grouping_sfh_sampling(
        *population, verbose=False, dt_myr=dt, method=method,
        rng=np.random.default_rng(14))
    formed = sfh.bin_masses(dt).value
    target = formed * (mass.value.sum() / formed.sum())
    return T, np.abs(mass.value - target) / target


def test_scheme_accuracy_order(population):
    # mass_balanced follows the history most closely, then stratified.
    error = {m: assign(population, m)[1].mean()
             for m in ("random", "stratified", "mass_balanced")}
    assert error["mass_balanced"] < error["stratified"] / 5
    assert error["stratified"] < error["random"]


@pytest.mark.parametrize("method", ["random", "stratified", "mass_balanced"])
def test_birth_time_does_not_depend_on_mass(population, method):
    T, _ = assign(population, method)
    mass = population[0] + population[1]
    assert abs(np.corrcoef(T, mass)[0, 1]) < 5 / np.sqrt(mass.size)


@pytest.mark.parametrize("method", ["stratified", "mass_balanced"])
def test_bin_counts_are_the_rounded_expectation(population, method):
    T, _ = assign(population, method)
    formed = SFHBase().bin_masses(10.0).value
    expected = T.size * formed / formed.sum()
    counts = np.bincount(T, minlength=formed.size)
    assert counts.sum() == T.size
    assert np.abs(counts - expected).max() < 1.0
