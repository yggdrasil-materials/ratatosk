"""Parity of the multi-peak fitting stage with the 1.9.0.75 notebook.

The notebook results in ``tests/resources/notebook/fitting`` were produced by the notebook's own code; see the
``README.md`` there. Checked for each test file: the resolvability verdict of the reference cycle, the dataset's band
regions, the calibrated peak shape, the fit specification of every half-cycle, and every fit result, field by field,
from ``peak_fitting.run`` called as the pipeline calls it.

Every test here runs only with the ``e2e`` marker. The fits are reproduced exactly only on a machine whose arithmetic
matches the one the notebook results were made on (see the ``README.md``): the optimiser amplifies last-bit
differences in its input, so on another CPU, BLAS kernel or set of NumPy SIMD loops a half-cycle can converge to a
different set of components. No tolerance absorbs that, so CI, which runs on several kinds of machine, leaves these out.
Numbers are compared as ``parity`` compares them, so the rounding noise that does not change a fit is not a failure.
P3 fits 430 half-cycles and takes about ten minutes.
"""

from __future__ import annotations

from functools import cache
from typing import Any, NamedTuple

import pytest
from notebook_results import FITTED, fitted, plain, read_json
from parity import assert_close

STAGE = "fitting"

pytestmark = pytest.mark.e2e


class Fitted(NamedTuple):
    """One test file taken through Cell 9 by the package, as the notebook results were written."""

    resolvability: dict[str, Any]
    band_set: dict[str, Any]
    shape: dict[str, Any]
    specs: dict[str, Any]
    results: list[dict[str, Any]]


@cache
def _fitted(name: str) -> Fitted:
    """
    Write what the fitting stage produced for a test file as the notebook results were written.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    Fitted
        Everything Cell 9 produces.
    """
    result = fitted(name)
    specs = {
        f"{k[0]}|{k[1]}": {s: getattr(sp, s) for s in type(sp).__slots__}
        for (_, _, sp, k) in result.jobs
    }
    return Fitted(
        plain(result.resolvability),
        plain(result.band_set),
        plain(result.shape),
        plain(specs),
        [plain({k: v for k, v in r.items() if k != "seconds"}) for r in result.results],
    )


@pytest.mark.parametrize("name", FITTED)
def test_resolvability(name: str) -> None:
    """The resolvability verdict on the reference cycle matches the notebook's Cell 9."""
    notebook = read_json(STAGE, name, "fitting.json")["resolvability"]
    assert_close(_fitted(name).resolvability, notebook, "resolvability")


@pytest.mark.parametrize("name", FITTED)
def test_band_set(name: str) -> None:
    """The band regions found for each step match the notebook's."""
    notebook = read_json(STAGE, name, "fitting.json")["band_sets"]
    assert_close(_fitted(name).band_set, notebook, "band_sets")


@pytest.mark.parametrize("name", FITTED)
def test_shape(name: str) -> None:
    """The calibrated peak shape matches the notebook's."""
    assert_close(
        _fitted(name).shape, read_json(STAGE, name, "fitting.json")["shape"], "shape"
    )


@pytest.mark.parametrize("name", FITTED)
def test_specs(name: str) -> None:
    """Every half-cycle's fit specification matches the notebook's."""
    assert_close(
        _fitted(name).specs, read_json(STAGE, name, "fitting.json")["specs"], "specs"
    )


@pytest.mark.parametrize("name", FITTED)
def test_fit_results(name: str) -> None:
    """Every half-cycle's fit, in the same order, matches the notebook's."""
    ours, theirs = _fitted(name).results, read_json(STAGE, name, "fit_results.json")
    assert [r["key"] for r in ours] == [r["key"] for r in theirs]
    for mine, notebook in zip(ours, theirs, strict=True):
        assert_close(mine, notebook, str(mine["key"]))
