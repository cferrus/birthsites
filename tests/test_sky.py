"""Tests for the Sun's position and heliocentric sky coordinates (l, b)."""

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import CartesianRepresentation, Galactic, Galactocentric

from birthsites.sampling import Positions

R_SUN = 8.5  # kpc


def nelemans_lb(x, y, z):
    """l and b exactly as Nelemans' original code computes them.

    His code puts the Sun at (0, R_SUN, 0), so compare with sun_height=0.
    """
    l = np.degrees(np.arctan(x / (y - R_SUN)))
    l = np.where(y > R_SUN, l - np.sign(x) * 180.0, l)
    b = np.degrees(np.arctan(z / np.hypot(x, y - R_SUN)))
    return l, b


def angle_diff(a, b):
    """Difference between two angles in degrees, wrapped to [-180, 180)."""
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


@pytest.fixture
def points():
    rng = np.random.default_rng(1)
    x = rng.uniform(-15.0, 15.0, 500)
    y = rng.uniform(-15.0, 15.0, 500)
    z = rng.uniform(-1.0, 1.0, 500)
    return x, y, z


def test_default_sun_matches_nelemans_2001():
    # Nelemans, Yungelson & Portegies Zwart (2001), A&A 375, 890, Sect. 4.1:
    # R_sun = 8.5 kpc, z_sun = -30 pc.
    sun = Positions(0.0, 0.0, 0.0).sun_position.to_value(u.kpc)
    np.testing.assert_allclose(sun, [0.0, R_SUN, -0.03])


def test_galactic_centre_appears_just_above_b_zero():
    # Seen from a Sun 30 pc below the plane, the centre sits slightly north.
    l, b, d = Positions(0.0, 0.0, 0.0).sky()
    np.testing.assert_allclose(b.to_value(u.deg), np.degrees(np.arctan(0.03 / R_SUN)))
    np.testing.assert_allclose(l.to_value(u.deg), 0.0)


def test_sky_matches_nelemans_original_code(points):
    l, b, _ = Positions(*points, sun_height=0.0).sky()
    l_ref, b_ref = nelemans_lb(*points)
    np.testing.assert_allclose(angle_diff(l.to_value(u.deg), l_ref), 0.0, atol=1e-9)
    np.testing.assert_allclose(b.to_value(u.deg), b_ref, atol=1e-9)


def test_l_is_the_mirror_of_the_iau_longitude(points):
    # The same points in astropy's Galactocentric frame (x from the Sun to the
    # centre, z to the north Galactic pole). With the Sun on +y here, that is
    # x_astropy = -y, y_astropy = x, z_astropy = z.
    x, y, z = points
    frame = Galactocentric(galcen_distance=R_SUN * u.kpc, z_sun=0 * u.pc, roll=0 * u.deg)
    rep = CartesianRepresentation(-y * u.kpc, x * u.kpc, z * u.kpc)
    iau = frame.realize_frame(rep).transform_to(Galactic())

    l, b, _ = Positions(x, y, z, sun_height=0.0).sky()
    # astropy ties its Galactocentric and Galactic frames to ICRS separately,
    # which leaves sub-arcsecond offsets; a mirrored l would be off by degrees.
    np.testing.assert_allclose(angle_diff((-l.to_value(u.deg)) % 360.0, iau.l.deg), 0.0, atol=1e-3)
    np.testing.assert_allclose(b.to_value(u.deg), iau.b.deg, atol=1e-3)
