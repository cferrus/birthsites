"""Tests for SFHBase: time conventions, units and input checking."""

import astropy.units as u
import numpy as np
import pytest

from birthsites import SFHBase


@pytest.fixture
def sfh():
    """A fresh SFHBase in Myr. pytest passes it to any test that names it."""
    return SFHBase()


def test_present_day_default(sfh):
    assert sfh.t_present == 13583 * u.Myr


def test_age_round_trip(sfh):
    T = np.array([12.0, 5000.0, 13000.0])
    back = sfh.T_from_age(sfh.age_at(T))
    np.testing.assert_allclose(back.to_value(u.Myr), T)


@pytest.mark.parametrize("unit, scale", [("Gyr", 1e-3), ("kyr", 1e3), ("yr", 1e6)])
def test_time_units_agree(sfh, unit, scale):
    other = SFHBase(time_unit=unit)
    np.testing.assert_allclose(
        other.total_sfr(8000 * scale).to_value(u.Msun / u.Myr),
        sfh.total_sfr(8000).to_value(u.Msun / u.Myr),
    )


def test_out_of_range_raises_without_clip():
    with pytest.raises(ValueError):
        SFHBase(clip=False).total_sfr(20000)
