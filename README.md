# birthsites

Star formation history and birth positions for the Milky Way. Give a birth time `T` and get star formation rates or Galactic positions back, with `astropy` units.

The model is the star formation history of Boissier & Prantzos (1999) as tabulated by Nelemans et al. (2004). It gives the star formation rate per unit area over Galactocentric radius and time, plus a bulge. birthsites provides several tools.

- Lookups of star formation rates and stellar mass formed
- Birth-time assignment function that spreads a population of systems over the star formation history
- Positional sampler that places each system in the Galaxy
- Plotting tools for the star formation history and sampled positions (sky maps, radial distribution, etc.)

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

- [Conventions](docs/conventions.md): Information about the mutable and immutable conventions set in the package, such as timescale (Ex: kyr, Gyr, Myr) and rng.
- [Model](docs/model.md): List of current and planned models that can be used in birthsites, and their important-to-know properties. 
- [Plots](docs/plots.md): Plots of the star formation history and of sampled positions (sky maps, radial distributions, etc.)
- [Positions](docs/positions.md): Guide to sampling positions in the Galaxy, reading them out in different frames and coordinate systems and more. 
- [Star Formation History](docs/star-formation-history.md): Guide to assigning a birth time to a system. 

## Quick Start

```python
import numpy as np
import astropy.units as u
from birthsites import PositionSampler

sampler = PositionSampler(rng=np.random.default_rng(42))

# One system born 8 Gyr after the Galaxy formed
pos = sampler.sample_positions(8000)
x, y, z = pos.cartesian()        # kpc
print(x, y, z)
# [0.9266472] kpc [-13.21754998] kpc [0.36894089] kpc

# 100,000 binaries with birth times that follow the star formation history
m1 = sampler.rng.uniform(0.2, 1.2, 100_000)    # primary masses in Msun
m2 = sampler.rng.uniform(0.2, 1.2, 100_000)    # secondary masses in Msun
T_bin, mass_per_bin = sampler.adaptive_grouping_sfh_sampling(m1, m2, dt_myr=10, verbose=False)
T = sampler.bin_to_T(T_bin, 10 * u.Myr)        # Myr
pos = sampler.sample_positions(T)
l, b, d = pos.sky()                            # deg, deg, kpc
print(T[:3])
# [3765.83173785 2195.48490427  575.12702504] Myr
print(l[:3], b[:3], d[:3])
# [ -1.98933112   1.50788419 -16.89644321] deg [1.79683234 1.10654949 0.07120642] deg [ 7.7596584  16.13619692  9.53524793] kpc
```

## Citation

If you use birthsites, please cite it along with the papers its model comes from. GitHub's "Cite this repository" button gives the citation from `CITATION.cff`.

- Boissier, S. & Prantzos, N. (1999), *MNRAS* **307**, 857, [doi:10.1046/j.1365-8711.1999.02699.x](https://doi.org/10.1046/j.1365-8711.1999.02699.x). The star formation history model.
- Nelemans, G., Yungelson, L. R. & Portegies Zwart, S. F. (2004), *MNRAS* **349**, 181, [doi:10.1111/j.1365-2966.2004.07479.x](https://doi.org/10.1111/j.1365-2966.2004.07479.x). The tabulated history and Galactic model used here.
- Nelemans, G., Yungelson, L. R., Portegies Zwart, S. F. & Verbunt, F. (2001), *A&A* **365**, 491, [doi:10.1051/0004-6361:20000147](https://doi.org/10.1051/0004-6361:20000147). The Galactic model Nelemans et al. (2004) refer to.
- Nelemans, G., Yungelson, L. R. & Portegies Zwart, S. F. (2001), *A&A* **375**, 890, [doi:10.1051/0004-6361:20010683](https://doi.org/10.1051/0004-6361:20010683). The Sun's default position.

## Authors

C. Melize Ferrus and Gijs Nelemans.

## License

BSD 3-Clause. See [`LICENSE`](LICENSE).
