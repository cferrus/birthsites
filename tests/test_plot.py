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


@pytest.mark.parametrize("method", ["face_on", "edge_on", "sky_map", "summary"])
def test_quantity_T_is_converted_not_misread_fig(method):
    # Before the fix, the unit was stripped, so 13 Gyr on a Myr model was
    # sampled at 13 Myr. Same seed and same birth time, so the two maps must
    # be identical.
    plain = getattr(make_plotter(), method)(T=13000.0, n=2000)
    quantity = getattr(make_plotter(), method)(T=13 * u.Gyr, n=2000)
    if method == "summary":
        plain, quantity = plain.axes[0], quantity.axes[0]
    np.testing.assert_array_equal(
        plain.collections[0].get_array(), quantity.collections[0].get_array()
    )


@pytest.mark.parametrize("method", ["radial_distribution", "distance_distribution"])
def test_quantity_T_is_converted_not_misread_hist(method):
    # Same check as above. These plots draw histogram bars instead of a
    # colour map, so compare the bar heights.
    plain = getattr(make_plotter(), method)(T=13000.0, n=2000)
    quantity = getattr(make_plotter(), method)(T=13 * u.Gyr, n=2000)
    np.testing.assert_array_equal(
        [bar.get_height() for bar in plain.patches],
        [bar.get_height() for bar in quantity.patches],
    )


@pytest.mark.parametrize("method", ["radial_distribution", "summary"])
def test_quantity_T_accepted(method):
    # Before the fix, these called float(T), which fails on a Quantity
    # with units.
    getattr(make_plotter(), method)(8 * u.Gyr, n=2000)


def test_title_uses_model_unit():
    ax = make_plotter(time_unit="Gyr").radial_distribution(8000 * u.Myr, n=2000)
    assert ax.get_title().startswith("T = 8 Gyr")


def test_several_times_rejected_where_one_is_needed():
    with pytest.raises(ValueError):
        make_plotter().radial_distribution([8000.0, 9000.0], n=2000)
