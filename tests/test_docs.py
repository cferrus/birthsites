"""Check that the examples in the README and docs/ run and print what they say.

In every ```python block, the comment lines directly under a print() call are
that call's expected output. The test runs each page's blocks in order, in one
namespace, and compares every printed number with those comments.
"""

import contextlib
import io
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
BLOCK = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)
NUMBER = re.compile(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")


def python_blocks(page):
    """Every ```python block on a page, in order."""
    return BLOCK.findall(page.read_text(encoding="utf-8"))


def expected_numbers(code):
    """Numbers in the comment lines that follow each print() call."""
    numbers = []
    lines = code.splitlines()
    for i, line in enumerate(lines):
        if not line.startswith("print("):
            continue
        # The expected output is the run of comment lines right after it.
        for comment in lines[i + 1:]:
            if not comment.startswith("#"):
                break
            numbers += NUMBER.findall(comment)
    return numbers


def test_readme_has_a_quick_start_example():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert re.search(r"^## quick start\s*$", text, re.IGNORECASE | re.MULTILINE)
    assert python_blocks(ROOT / "README.md")


@pytest.mark.parametrize(
    "page", [p for p in PAGES if python_blocks(p)], ids=lambda p: p.name
)
def test_examples_print_what_the_page_says(page):
    if any("import matplotlib" in code for code in python_blocks(page)):
        matplotlib = pytest.importorskip("matplotlib")
        matplotlib.use("Agg")

    namespace, expected, printed = {}, [], []
    for code in python_blocks(page):
        expected += expected_numbers(code)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(code, str(page), "exec"), namespace)
        printed += NUMBER.findall(out.getvalue())

    if "plt" in namespace:
        namespace["plt"].close("all")

    assert len(printed) == len(expected), (
        f"{page.name}: printed {len(printed)} numbers, the page shows {len(expected)}"
    )
    # NumPy prints 8 significant digits, so compare to that precision.
    np.testing.assert_allclose(
        np.array(printed, dtype=float), np.array(expected, dtype=float),
        rtol=1e-6, atol=1e-8,
    )
