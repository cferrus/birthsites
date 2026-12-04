"""Frozen star-formation-history tables from Nelemans et al. 2004."""

from __future__ import annotations

import numpy as np
from astropy import units as u

_trapz = getattr(np, "trapezoid", np.trapz)  # numpy >= 2.0 renamed trapz

# SFR_disc: (16, 13) grid. Axis 0 -> SFR_t (Myr), axis 1 -> SFR_R_disc (kpc).
SFR_disc = np.array([
  [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
  [2.1400E+01, 2.1400E+01, 1.7490E+00, 6.6570E-01, 2.8459E-01, 1.3149E-01, 6.4415E-02, 3.3110E-02, 9.8793E-03, 3.3465E-03, 1.2592E-03, 4.0308E-04, 1.3619E-04],
  [5.2741E+01, 5.2741E+01, 3.2835E+00, 1.1407E+00, 4.5782E-01, 2.0215E-01, 9.5746E-02, 4.7957E-02, 1.3793E-02, 4.5833E-03, 1.7248E-03, 5.5220E-04, 1.8658E-04],
  [1.8566E+02, 1.8566E+02, 1.0151E+01, 3.2820E+00, 1.2275E+00, 5.0583E-01, 2.3167E-01, 1.1051E-01, 3.0054E-02, 9.6826E-03, 3.7240E-03, 1.1927E-03, 4.0310E-04],
  [4.1939E+02, 4.1939E+02, 3.4220E+01, 1.1431E+01, 4.2246E+00, 1.7242E+00, 7.6345E-01, 3.5981E-01, 9.4973E-02, 2.9762E-02, 1.1339E-02, 3.6367E-03, 1.2301E-03],
  [4.0519E+02, 4.0519E+02, 6.4758E+01, 2.3491E+01, 9.4016E+00, 3.9277E+00, 1.7747E+00, 8.3396E-01, 2.2657E-01, 6.9737E-02, 2.6553E-02, 8.5404E-03, 2.8935E-03],
  [3.7161E+02, 3.7161E+02, 7.8669E+01, 3.5347E+01, 1.5174E+01, 6.7169E+00, 3.2271E+00, 1.5787E+00, 4.2989E-01, 1.3695E-01, 5.2380E-02, 1.6724E-02, 5.6818E-03],
  [2.9863E+02, 2.9863E+02, 8.5461E+01, 4.1794E+01, 2.0025E+01, 9.8152E+00, 4.8369E+00, 2.3978E+00, 6.7913E-01, 2.2340E-01, 8.5101E-02, 2.8139E-02, 9.5990E-03],
  [2.2049E+02, 2.2049E+02, 8.3445E+01, 4.4238E+01, 2.2686E+01, 1.1554E+01, 6.0188E+00, 3.2392E+00, 9.3604E-01, 3.1813E-01, 1.2445E-01, 3.9695E-02, 1.3975E-02],
  [1.2739E+02, 1.2739E+02, 6.7115E+01, 4.1712E+01, 2.4551E+01, 1.4001E+01, 7.7231E+00, 4.3227E+00, 1.4238E+00, 4.9025E-01, 1.9797E-01, 6.5754E-02, 2.2870E-02],
  [7.0114E+01, 7.0114E+01, 5.2664E+01, 3.6050E+01, 2.3105E+01, 1.4220E+01, 8.5370E+00, 5.0712E+00, 1.7691E+00, 6.4403E-01, 2.6232E-01, 8.9170E-02, 3.2166E-02],
  [3.4378E+01, 3.4378E+01, 3.5360E+01, 2.7245E+01, 1.9268E+01, 1.2973E+01, 8.4415E+00, 5.3780E+00, 2.1122E+00, 8.3154E-01, 3.5131E-01, 1.2299E-01, 4.4713E-02],
  [1.7350E+01, 1.7350E+01, 2.0766E+01, 1.8165E+01, 1.4210E+01, 1.0456E+01, 7.3844E+00, 5.1058E+00, 2.2749E+00, 9.8425E-01, 4.3667E-01, 1.5936E-01, 5.9058E-02],
  [1.0294E+01, 1.0294E+01, 1.4335E+01, 1.3521E+01, 1.1237E+01, 8.7075E+00, 6.4460E+00, 4.6259E+00, 2.2496E+00, 1.0344E+00, 4.7478E-01, 1.7860E-01, 6.7319E-02],
  [8.0903E+00, 8.0903E+00, 9.1227E+00, 9.2050E+00, 8.1741E+00, 6.7149E+00, 5.2418E+00, 3.9979E+00, 2.1089E+00, 1.0432E+00, 4.9982E-01, 1.9573E-01, 7.5184E-02],
  [6.4642E+00, 6.4642E+00, 5.7883E+00, 6.0321E+00, 5.6678E+00, 4.9212E+00, 4.0442E+00, 3.2010E+00, 1.8702E+00, 9.9303E-01, 4.9952E-01, 2.0530E-01, 8.1734E-02],
], dtype=np.float64) * 1e3 * (u.Msun / u.Myr / u.kpc**2)
# ^ The grid is stored exactly as Boissier & Prantzos tabulate it, in
# Msun/pc^2/Gyr -- their solar-neighbourhood value, 3.2, is the R=8 kpc entry
# of the last row verbatim. Converting to Msun/Myr/kpc^2 is pc^2 -> kpc^2
# (x1e6) and Gyr -> Myr (/1e3), so x1e3 net. Note this is NOT the x1e6 that
# converts the SFR_tot_* arrays below: those are tabulated in Msun/yr, a
# different unit in a different table. The R and t axes being kpc and Gyr says
# nothing about the units of Sigma itself.

SFR_R_disc = np.ascontiguousarray(
    [0., 1.3, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 14.0, 16.5, 19.0],
    dtype=np.float64) * u.kpc                                        # kpc

SFR_t = np.ascontiguousarray(
    [0., 12, 32, 101, 301, 604, 1024, 1520, 2087, 3045,
     4126, 5612, 7504, 9125, 11016, 13583], dtype=np.float64) * u.Myr  # Myr

SFR_tot_disc = np.array([
    0., .377422, 0.874993, 2.99774, 7.21658, 8.35363, 8.93403, 8.67373,
    7.91223, 6.58928, 5.46237, 4.30698, 3.2699, 2.69487, 2.16498, 1.69729]) * 1e6 * u.Msun / u.Myr

SFR_tot_bulge = np.array([
    0., 0.34571, 0.838459, 2.93298, 6.77436, 6.96333, 6.64068, 5.63008,
    4.42544, 2.80634, 1.75212, 0.984976, 0.535645, 0.344391, 0.242374, 0.17385]) * 1e6 * u.Msun / u.Myr

SFR_tot = SFR_tot_disc + SFR_tot_bulge

SFR_tot_int = np.array([
    0., 4.339e+06, 2.870e+07, 2.924e+08, 2.285e+09, 6.725e+09, 1.321e+10,
    2.062e+10, 2.817e+10, 3.858e+10, 4.756e+10, 5.686e+10, 6.546e+10,
    7.101e+10, 7.616e+10, 8.165e+10]) * u.Msun

# Envelope table: the per-node maximum of R * Sigma, NOT of Sigma, so it is a
# radially integrated rate (per kpc, not per kpc^2). It is stored with a 1e-9
# factor baked in -- Nelemans' original code restores it as `1.1e9 * SFR_max`,
# the 1.1 being a 10% safety cushion on the rejection envelope. With SFR_disc
# in Msun/Myr/kpc^2 the matching factor is 1e12. sampling.RSIGMA_MAX recomputes
# this from SFR_disc directly and is exact, so nothing needs the cushion.
SFR_max = np.array([
    0., 2.870e-08, 7.048e-08, 2.478e-07, 5.624e-07, 5.529e-07, 5.147e-07,
    4.249e-07, 3.281e-07, 2.122e-07, 1.581e-07, 1.098e-07, 7.301e-08,
    5.619e-08, 4.100e-08, 2.953e-08]) * 1e12 * (u.Msun / u.Myr / u.kpc)

# ----- derived -------------------------------------------------------------
# Bulge share of the total SFR at each SFR_t node.
BULGE_FRAC = np.divide(SFR_tot_bulge, SFR_tot,
                       out=np.zeros_like(SFR_tot), where=SFR_tot > 0)
BULGE_FRAC[0] = BULGE_FRAC[1]          # t=0 node is 0/0

# Radially integrated disc profile, \int R Sigma(R) dR, at each time node.
# The vertical factor is deliberately NOT folded in here: SFHBase.disc_norm
# multiplies by 2 * hz, so the normalisation tracks the scale height actually
# in use rather than a value frozen at import time.
_R_FINE = np.linspace(0.0, SFR_R_disc[-1].value, 20001)
DISC_INTEGRAL = np.ascontiguousarray([
    _trapz(_R_FINE * np.interp(_R_FINE, SFR_R_disc.value, SFR_disc[i].value), _R_FINE)
    for i in range(SFR_t.size)])

# ----- time convention -----------------------------------------------------
# T is time elapsed SINCE THE BIRTH OF THE GALAXY, in Myr. It runs forward:
#
#     T = 0      -> the Galaxy forms; the OLDEST stars are born here
#     T = 13583  -> the present day; the YOUNGEST stars are born here
#
# This is the opposite sense to lookback time / stellar age. A system with
# T = 13000 is 583 Myr old, not 13 Gyr old. Use SFHBase.age_at / .T_from_age
# to convert.
T_BIRTH = SFR_t[0]      # 0.0 Myr, Galaxy formation
T_PRESENT = SFR_t[-1]  # 13583.0 Myr, today
GALAXY_AGE = T_PRESENT - T_BIRTH

# Backwards-compatible aliases used by the range checks.
T_MIN = T_BIRTH
T_MAX = T_PRESENT

R_MAX = SFR_R_disc[-1]

# ____

# model_type = {
#     "name": "Nelemans et al. (2004)"
#     # SFR surface density, shape (n_t, n_R) = (16, 13)
#     "SFR_disc": np.array([
#   [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
#   [2.1400E+01, 2.1400E+01, 1.7490E+00, 6.6570E-01, 2.8459E-01, 1.3149E-01, 6.4415E-02, 3.3110E-02, 9.8793E-03, 3.3465E-03, 1.2592E-03, 4.0308E-04, 1.3619E-04],
#   [5.2741E+01, 5.2741E+01, 3.2835E+00, 1.1407E+00, 4.5782E-01, 2.0215E-01, 9.5746E-02, 4.7957E-02, 1.3793E-02, 4.5833E-03, 1.7248E-03, 5.5220E-04, 1.8658E-04],
#   [1.8566E+02, 1.8566E+02, 1.0151E+01, 3.2820E+00, 1.2275E+00, 5.0583E-01, 2.3167E-01, 1.1051E-01, 3.0054E-02, 9.6826E-03, 3.7240E-03, 1.1927E-03, 4.0310E-04],
#   [4.1939E+02, 4.1939E+02, 3.4220E+01, 1.1431E+01, 4.2246E+00, 1.7242E+00, 7.6345E-01, 3.5981E-01, 9.4973E-02, 2.9762E-02, 1.1339E-02, 3.6367E-03, 1.2301E-03],
#   [4.0519E+02, 4.0519E+02, 6.4758E+01, 2.3491E+01, 9.4016E+00, 3.9277E+00, 1.7747E+00, 8.3396E-01, 2.2657E-01, 6.9737E-02, 2.6553E-02, 8.5404E-03, 2.8935E-03],
#   [3.7161E+02, 3.7161E+02, 7.8669E+01, 3.5347E+01, 1.5174E+01, 6.7169E+00, 3.2271E+00, 1.5787E+00, 4.2989E-01, 1.3695E-01, 5.2380E-02, 1.6724E-02, 5.6818E-03],
#   [2.9863E+02, 2.9863E+02, 8.5461E+01, 4.1794E+01, 2.0025E+01, 9.8152E+00, 4.8369E+00, 2.3978E+00, 6.7913E-01, 2.2340E-01, 8.5101E-02, 2.8139E-02, 9.5990E-03],
#   [2.2049E+02, 2.2049E+02, 8.3445E+01, 4.4238E+01, 2.2686E+01, 1.1554E+01, 6.0188E+00, 3.2392E+00, 9.3604E-01, 3.1813E-01, 1.2445E-01, 3.9695E-02, 1.3975E-02],
#   [1.2739E+02, 1.2739E+02, 6.7115E+01, 4.1712E+01, 2.4551E+01, 1.4001E+01, 7.7231E+00, 4.3227E+00, 1.4238E+00, 4.9025E-01, 1.9797E-01, 6.5754E-02, 2.2870E-02],
#   [7.0114E+01, 7.0114E+01, 5.2664E+01, 3.6050E+01, 2.3105E+01, 1.4220E+01, 8.5370E+00, 5.0712E+00, 1.7691E+00, 6.4403E-01, 2.6232E-01, 8.9170E-02, 3.2166E-02],
#   [3.4378E+01, 3.4378E+01, 3.5360E+01, 2.7245E+01, 1.9268E+01, 1.2973E+01, 8.4415E+00, 5.3780E+00, 2.1122E+00, 8.3154E-01, 3.5131E-01, 1.2299E-01, 4.4713E-02],
#   [1.7350E+01, 1.7350E+01, 2.0766E+01, 1.8165E+01, 1.4210E+01, 1.0456E+01, 7.3844E+00, 5.1058E+00, 2.2749E+00, 9.8425E-01, 4.3667E-01, 1.5936E-01, 5.9058E-02],
#   [1.0294E+01, 1.0294E+01, 1.4335E+01, 1.3521E+01, 1.1237E+01, 8.7075E+00, 6.4460E+00, 4.6259E+00, 2.2496E+00, 1.0344E+00, 4.7478E-01, 1.7860E-01, 6.7319E-02],
#   [8.0903E+00, 8.0903E+00, 9.1227E+00, 9.2050E+00, 8.1741E+00, 6.7149E+00, 5.2418E+00, 3.9979E+00, 2.1089E+00, 1.0432E+00, 4.9982E-01, 1.9573E-01, 7.5184E-02],
#   [6.4642E+00, 6.4642E+00, 5.7883E+00, 6.0321E+00, 5.6678E+00, 4.9212E+00, 4.0442E+00, 3.2010E+00, 1.8702E+00, 9.9303E-01, 4.9952E-01, 2.0530E-01, 8.1734E-02],
# ], dtype=np.float64) * 1e3 * (u.Msun / u.Myr / u.kpc**2),
#     # axis 0 of SFR_disc
#     "t_grid": np.array([0, 12, 32, 101, 301, 604, 1024, 1520, 2087, 3045, 4126, 5612, 7504, 9125, 11016, 13583], dtype=np.int16) * u.Myr  # Myr,
#     # axis 1 of SFR_disc
#     "R_grid": np.array([0, 1.3, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 14.0, 16.5, 19.0], dtype=np.float64) * u.kpc 
#     # scalar parameters
#     "R_disc": ... * u.kpc,
#     "h_z": ... * u.kpc,
# }