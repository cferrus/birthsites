"""Tests for SFHPlotter's handling of birth times given with units."""

import astropy.units as u
import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from birthsites import PositionSampler, SFHPlotter  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    """Close every figure a test opens, so they do not pile up in memory."""
    yield
    plt.close("all")


def make_plotter(**kwargs):
    return SFHPlotter(PositionSampler(rng=np.random.default_rng(3), **kwargs))


def test_quantity_T_is_converted_not_misread():
    # Regression: the unit was stripped, so 13 Gyr on a Myr model was sampled
    # at 13 Myr. Same seed, same birth time: the two maps must be identical.
    plain = make_plotter().face_on(T=13000.0, n=2000)
    quantity = make_plotter().face_on(T=13 * u.Gyr, n=2000)
    np.testing.assert_array_equal(
        plain.collections[0].get_array(), quantity.collections[0].get_array()
    )


@pytest.mark.parametrize("method", ["radial_distribution", "summary"])
def test_quantity_T_accepted(method):
    # Regression: these called float(T), which raises on a Quantity with units.
    getattr(make_plotter(), method)(8 * u.Gyr, n=2000)


def test_title_uses_model_unit():
    ax = make_plotter(time_unit="Gyr").radial_distribution(8000 * u.Myr, n=2000)
    assert ax.get_title().startswith("T = 8 Gyr")


def test_several_times_rejected_where_one_is_needed():
    with pytest.raises(ValueError):
        make_plotter().radial_distribution([8000.0, 9000.0], n=2000)
