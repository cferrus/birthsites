# birthsites

Star formation history and birth positions for the Milky Way. Give a birth time `T` and get star formation rates or Galactic positions back, with `astropy` units.

The model is the star formation history of Boissier & Prantzos (1999) as tabulated by Nelemans et al. (2004). It gives the star formation rate per unit area over Galactocentric radius and time, plus a bulge. birthsites provides three tools.

- Lookups of star formation rates and stellar mass formed
- Age-assignment function that spreads a population of systems over the stellar history
- Positional sampler that places each system in the Galaxy
- Plotting mechanism for different frameworks of interest (sky maps, radial distribution, etc.)

## Install

birthsites is not on PyPI yet. Install it from GitHub.

```shell
pip install git+https://github.com/cferrus/birthsites.git
```

It needs `numpy`, `scipy` and `astropy`. The plotting tools also need `matplotlib`, which the `plotting` extra installs.

```shell
pip install "birthsites[plotting] @ git+https://github.com/cferrus/birthsites.git"
```

For development, clone the repository and install it in editable mode with the test tools.

```shell
git clone https://github.com/cferrus/birthsites.git
cd birthsites
pip install -e ".[dev]"
```

## Further Documentation

- [Conventions](docs/conventions.md) | Information about the mutable and immutable conventions set in the package, such as timescale (Ex: kyr, Gyr, Myr) and rng.
- [Model](docs/model.md) | List of current and planned models that can be used in birthsites, and their important-to-know properties. 
- [Plots](docs/plots.md) | Guide to plotting mechanism and its variations
- [Positions](docs/positions.md) | Guide to setting a different coordinate system than the default (Galactocentric Cartesian) for the galactic distribution. 
- [Star Formation History](docs/star-formation-history.md) | Guide to assigning a stellar age to a celestial system. 

## Quick start

```python
import numpy as np
from birthsites import PositionSampler

sampler = PositionSampler(rng=np.random.default_rng(42))

# One system born 8 Gyr after the Galaxy formed
pos = sampler.sample_positions(8000)
x, y, z = pos.cartesian()        # kpc
print(x, y, z)
# [0.9266472] kpc [-13.21754998] kpc [0.36894089] kpc

# A million systems with random birth times
T = sampler.rng.uniform(0, 13583, 1_000_000)
pos = sampler.sample_positions(T)
l, b, d = pos.sky()              # deg, deg, kpc
R, phi, z = pos.cylindrical()    # kpc, rad, kpc
print(l[:3], b[:3], d[:3])
# [-61.4003871  4.004737  12.0402332] deg [1.13130125  -1.65578794  -0.94679759] deg
# [7.88556176  8.6305565  5.33697778] kpc
print(R[:3], phi[:3], z[:3])
# [8.38154681  0.61173142  3.46481646] kpc [0.59905359  -2.96762044  1.89786415] rad
# [0.12568976  -0.27937932  -0.11818813] kpc
```

Every method accepts a single value or an array and returns an array, of length 1 for a single value.


## Citation

If you use birthsites, please cite it along with the papers its model comes from. GitHub's "Cite this repository" button gives the citation from `CITATION.cff`.

- Boissier, S. & Prantzos, N. (1999), *MNRAS* **307**, 857. The star formation history model.
- Nelemans, G., Yungelson, L. R. & Portegies Zwart, S. F. (2004), *MNRAS* **349**, 181. The tabulated history and Galactic model used here.

## Authors

C. Melize Ferrus and Gijs Nelemans.

## License

BSD 3-Clause. See [`LICENSE`](LICENSE).
