"""Regenerate the images in docs/plots.md from the page's own examples.

Run from the repository root:  python docs/images/make_images.py

Each python block in docs/plots.md is run in order, and every figure it opens
is saved under the next name in NAMES. The examples use a fixed seed, so the
images are the same on every run with the same package versions.
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAGE = Path("docs/plots.md")
OUT = Path("docs/images")
NAMES = [
    [],                                  # imports and set-up: no figure
    ["sfr_map"],
    ["total_sfr"],
    ["radial_distribution"],
    ["sky_map"],
    ["summary"],
    ["face_on"],
    ["edge_on"],
]

blocks = re.findall(r"^```python\n(.*?)^```", PAGE.read_text(), re.M | re.S)
namespace = {}
assert len(blocks) == len(NAMES), (len(blocks), len(NAMES))
for code, names in zip(blocks, NAMES):
    exec(compile(code, str(PAGE), "exec"), namespace)
    figures = [plt.figure(n) for n in plt.get_fignums()]
    assert len(figures) == len(names), (len(figures), names)
    for fig, name in zip(figures, names):
        fig.savefig(OUT / f"{name}.png", dpi=100, bbox_inches="tight")
        print("wrote", OUT / f"{name}.png")
    plt.close("all")
