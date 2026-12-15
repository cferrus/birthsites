"""Check that the README's Quick start runs and prints what it says it does."""

import contextlib
import io
import re
from pathlib import Path

import numpy as np

README = Path(__file__).resolve().parent.parent / "README.md"
NUMBER = re.compile(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")


def quick_start_block():
    """Return the first ```python block under the Quick start heading."""
    text = README.read_text(encoding="utf-8")
    # Match the heading in any capitalisation, e.g. "Quick start" or "Quick Start".
    heading = re.search(r"^## quick start\s*$", text, re.IGNORECASE | re.MULTILINE)
    assert heading, "No '## Quick start' heading in the README."
    section = text[heading.end():]
    return section.split("```python\n", 1)[1].split("```", 1)[0]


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
    return np.array(numbers, dtype=float)


def test_quick_start_output_matches_readme():
    code = quick_start_block()
    expected = expected_numbers(code)
    assert expected.size > 0, "No expected output found in the Quick start."

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, str(README), "exec"), {})
    printed = np.array(NUMBER.findall(out.getvalue()), dtype=float)

    # NumPy prints 8 significant digits, so compare to that precision.
    np.testing.assert_allclose(printed, expected, rtol=1e-6, atol=1e-8)
