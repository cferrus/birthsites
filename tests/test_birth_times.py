"""Tests for birth-time binning: bin edges, bin masses and bin_to_T."""

import astropy.units as u
import numpy as np
import pytest
from scipy.integrate import quad

from birthsites import SFHBase
from birthsites.data import SFR_t, SFR_tot_int

HISTORY_MYR = 13583.0


@pytest.fixture
def sfh():
    return SFHBase()


def test_cumulative_mass_matches_table_at_nodes(sfh):
    # The tabulated cumulative masses have four significant figures.
    np.testing.assert_allclose(
        sfh.cumulative_mass(SFR_t).value, SFR_tot_int.value, rtol=5e-4
    )


@pytest.mark.parametrize("T", [5.0, 250.0, 3000.0, 13583.0])
def test_cumulative_mass_is_integral_of_total_sfr(sfh, T):
    nodes = SFR_t.to_value(u.Myr)
    expected, _ = quad(
        lambda t: sfh.total_sfr(t).to_value(u.Msun / u.Myr)[0],
        0.0, T, points=nodes[(nodes > 0) & (nodes < T)], limit=200,
    )
    np.testing.assert_allclose(sfh.cumulative_mass(T).value[0], expected, rtol=1e-8)


@pytest.mark.parametrize("dt", [1.0, 7.0, 1000.0])
def test_bin_masses_sum_to_total_formed(sfh, dt):
    total = sfh.cumulative_mass(HISTORY_MYR).value[0]
    np.testing.assert_allclose(sfh.bin_masses(dt).sum().value, total, rtol=1e-12)


def test_first_bin_gets_its_mass(sfh):
    # Before the fix, bins were weighted by the SFR at their left edge, which
    # gave the first bin no mass, since the SFR is zero at Galaxy formation.
    masses = sfh.bin_masses(1000)
    step = HISTORY_MYR / masses.size
    assert masses[0].value > 0
    np.testing.assert_allclose(masses[0].value, sfh.cumulative_mass(step).value[0])


def test_bin_to_T_gives_midpoints_inside_history(sfh):
    n_bins = sfh.bin_masses(1000).size
    T = sfh.bin_to_T(np.arange(n_bins), 1000).to_value(u.Myr)
    step = HISTORY_MYR / n_bins
    np.testing.assert_allclose(T, (np.arange(n_bins) + 0.5) * step)
    assert T.max() < HISTORY_MYR


def test_t_present_does_not_truncate_history(sfh):
    # Before the fix, the bins stopped at t_present instead of the present day.
    early = SFHBase(t_present=13000)
    np.testing.assert_array_equal(early.bin_masses(1.0).value, sfh.bin_masses(1.0).value)


def test_bin_to_T_rejects_out_of_range_index(sfh):
    with pytest.raises(ValueError):
        sfh.bin_to_T(13583, 1.0)      # 1 Myr bins are numbered 0 to 13582


@pytest.mark.parametrize("dt", [0.0, -1.0, np.nan, 1e6])
@pytest.mark.parametrize("method", ["SFR_Granular", "bin_masses", "bin_to_T"])
def test_invalid_dt_raises(sfh, method, dt):
    args = (0, dt) if method == "bin_to_T" else (dt,)
    with pytest.raises(ValueError):
        getattr(sfh, method)(*args)


def test_dt_is_read_in_time_unit(sfh):
    gyr = SFHBase(time_unit="Gyr")
    np.testing.assert_allclose(gyr.bin_masses(0.1).value, sfh.bin_masses(100).value)


def test_assignment_follows_bin_masses(sfh):
    # With exact per-bin counts, each bin's share of systems matches its share
    # of the mass formed, to within one system.
    n = 100_000
    T, _ = sfh.adaptive_grouping_sfh_sampling(
        np.ones(n), np.zeros(n), verbose=False, method="stratified", dt_myr=500,
    )
    expected = sfh.bin_masses(500).value
    expected = n * expected / expected.sum()
    counts = np.bincount(T, minlength=expected.size)
    assert np.all(np.abs(counts - expected) <= 1)

def test_bins_do_not_depend_on_time_unit():
    myr = SFHBase(time_unit="Myr")
    gyr = SFHBase(time_unit="Gyr")
    # The same 1 Myr bins, written in each instance's own unit.
    np.testing.assert_allclose(gyr.bin_masses(0.001).value, myr.bin_masses(1).value)
    idx = np.arange(10)
    np.testing.assert_allclose(
        gyr.bin_to_T(idx, 0.001).to_value(u.Myr),
        myr.bin_to_T(idx, 1).to_value(u.Myr),
    )
