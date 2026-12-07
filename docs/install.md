# Installation

birthsites is not on PyPI yet. Install it from GitHub.

```shell
pip install git+https://github.com/cferrus/birthsites.git
```

It needs `numpy`, `scipy` and `astropy`. The plotting tools also need `matplotlib`, which the `plotting` extra installs.

```shell
pip install "birthsites[plotting] @ git+https://github.com/cferrus/birthsites.git"
```

To work on birthsites itself, see [Development](development.md).
