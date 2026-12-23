"""Parity of the quality stage, closure and integral fidelity, with the 1.9.0.75 notebook.

The notebook results in ``tests/resources/notebook/quality`` were produced by the notebook's own code; see the
``README.md`` there. Checked for each test file: the half-cycles sampled, every closure interval, the integral fidelity
of every half-cycle, and the two report blocks, from ``assessment.run`` called as the pipeline calls it.

Every test here runs only with the ``e2e`` marker, because the closure intervals come from fits, which reproduce exactly only on a
machine whose arithmetic matches the one the notebook results were made on; see the ``README.md`` of the fitting
results. Numbers are compared as ``parity`` compares them. P3 fits 430 half-cycles first.
"""

from __future__ import annotations

from typing import Any

import pytest
from notebook_results import FITTED, assessed, plain, read_json
from parity import assert_close

from ratatosk import quality

pytestmark = pytest.mark.e2e

STAGE = "quality"


def _notebook(name: str) -> dict[str, Any]:
    """
    Read a test file's notebook results.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    dict[str, Any]
        Its ``quality.json``.
    """
    return read_json(STAGE, name, "quality.json")


@pytest.mark.parametrize("name", FITTED)
def test_closure(name: str) -> None:
    """The sampled half-cycles and their closure intervals match the notebook's Cell 10."""
    ours, notebook = assessed(name), _notebook(name)
    assert notebook["closure_sample"] == quality.CLOSURE_SAMPLE_DEFAULT
    assert plain(sorted([list(k) for k in ours.sampled])) == notebook["sampled"]
    assert_close(plain(ours.closure), notebook["closure"], "closure")


@pytest.mark.parametrize("name", FITTED)
def test_fidelity(name: str) -> None:
    """Every half-cycle's integral fidelity matches the notebook's."""
    ours = {f"{c}|{s}": v for (c, s), v in sorted(assessed(name).fidelity.items())}
    assert_close(plain(ours), _notebook(name)["fidelity"], "fidelity")


@pytest.mark.parametrize("name", FITTED)
def test_reports(name: str) -> None:
    """The closure and fidelity reports match the notebook's, word for word."""
    ours, notebook = assessed(name), _notebook(name)
    assert quality.describe_partition(ours.closure) == notebook["describe_partition"]
    assert quality.describe_fidelity(ours.fidelity) == notebook["describe_fidelity"]
