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

import gzip
import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest
from parity import assert_close

from ratatosk import (
    classes,
    detection,
    fitting,
    integrity,
    io,
    peak_fitting,
    preprocess,
)

BASE_DIR = Path.cwd()
NOTEBOOK_RESULTS = BASE_DIR / "tests" / "resources" / "notebook" / "fitting"
XLS = BASE_DIR / "tests" / "resources" / "xls"
CELLS = {
    "mnc111": (XLS / "JQ_MNC111_3-4.5V_0.1C_B_08052026.xlsx", 278.0),
    "p3": (XLS / "JQ-P3-NaNiMnO2-35_-2-4.2V-0.1C-A-20062025.xlsx", 160.0),
}
PARAMS = list(CELLS)

pytestmark = pytest.mark.e2e


def _plain(value: Any) -> Any:
    """
    Convert a value to what JSON would make of it, as the notebook results were written.

    Parameters
    ----------
    value : Any
        Any value in a fit result or specification.

    Returns
    -------
    Any
        The value after a JSON round trip, with the same conversions the generator used.
    """

    def default(o: object) -> object:
        """
        Convert what JSON cannot write.

        Parameters
        ----------
        o : object
            The value.

        Returns
        -------
        object
            Its JSON-writable form.
        """
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, pd.DataFrame):
            return o.to_dict(orient="list")
        if isinstance(o, (tuple, set)):
            return list(o)
        return repr(o)

    return json.loads(json.dumps(value, default=default, sort_keys=True))


class Fitted(NamedTuple):
    """One test file taken through Cell 9 by the package."""

    resolvability: dict[str, Any]
    band_set: dict[str, Any]
    shape: dict[str, Any]
    specs: dict[str, Any]
    results: list[dict[str, Any]]


def _fit(name: str) -> Fitted:
    """
    Take a test file through the stages before fitting, then through the fitting stage, as the pipeline does.

    Parameters
    ----------
    name : str
        The test file, a key of ``CELLS``.

    Returns
    -------
    Fitted
        Everything Cell 9 produces.
    """
    path, theoretical = CELLS[name]
    parameters = classes.Parameters()
    parameters.theoretical_capacity.mah_g = theoretical
    dataset = io.load_data(path, parameters)
    assert dataset is not None
    preprocessed = preprocess.run(dataset)
    checked = integrity.run(dataset, preprocessed.signals, preprocessed.window)
    found = detection.run(dataset, preprocessed, checked, verbose=False).detection
    result = peak_fitting.run(dataset, preprocessed, checked, found, verbose=False)
    fitting.release_workers()
    specs = {
        f"{k[0]}|{k[1]}": {s: getattr(sp, s) for s in type(sp).__slots__}
        for (_, _, sp, k) in result.jobs
    }
    return Fitted(
        _plain(result.resolvability),
        _plain(result.band_set),
        _plain(result.shape),
        _plain(specs),
        [
            _plain({k: v for k, v in r.items() if k != "seconds"})
            for r in result.results
        ],
    )


@pytest.fixture(scope="module", name="fitted")
def fixture_fitted() -> dict[str, Fitted]:
    """Each test file fitted on first use."""
    return {}


def _get(fitted: dict[str, Fitted], name: str) -> Fitted:
    """
    Fit a test file once per module.

    Parameters
    ----------
    fitted : dict[str, Fitted]
        The module's cache.
    name : str
        The test file.

    Returns
    -------
    Fitted
        Its fit.
    """
    if name not in fitted:
        fitted[name] = _fit(name)
    return fitted[name]


def _notebook(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Read a test file's notebook results.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    tuple[dict[str, Any], list[dict[str, Any]]]
        The summary and the fit results.
    """
    summary = json.loads(
        (NOTEBOOK_RESULTS / name / "fitting.json").read_text(encoding="utf-8")
    )
    with gzip.open(
        NOTEBOOK_RESULTS / name / "fit_results.json.gz", "rt", encoding="utf-8"
    ) as handle:
        results = json.load(handle)
    return summary, results


@pytest.mark.parametrize("name", PARAMS)
def test_resolvability(name: str, fitted: dict[str, Fitted]) -> None:
    """The resolvability verdict on the reference cycle matches the notebook's Cell 9."""
    assert_close(_get(fitted, name).resolvability, _notebook(name)[0]["resolvability"])


@pytest.mark.parametrize("name", PARAMS)
def test_band_set(name: str, fitted: dict[str, Fitted]) -> None:
    """The band regions found for each step match the notebook's."""
    assert_close(_get(fitted, name).band_set, _notebook(name)[0]["band_sets"])


@pytest.mark.parametrize("name", PARAMS)
def test_shape(name: str, fitted: dict[str, Fitted]) -> None:
    """The calibrated peak shape matches the notebook's."""
    assert_close(_get(fitted, name).shape, _notebook(name)[0]["shape"])


@pytest.mark.parametrize("name", PARAMS)
def test_specs(name: str, fitted: dict[str, Fitted]) -> None:
    """Every half-cycle's fit specification matches the notebook's."""
    assert_close(_get(fitted, name).specs, _notebook(name)[0]["specs"])


@pytest.mark.parametrize("name", PARAMS)
def test_fit_results(name: str, fitted: dict[str, Fitted]) -> None:
    """Every half-cycle's fit, in the same order, matches the notebook's."""
    ours, theirs = _get(fitted, name).results, _notebook(name)[1]
    assert [r["key"] for r in ours] == [r["key"] for r in theirs]
    for mine, notebook in zip(ours, theirs, strict=True):
        assert_close(mine, notebook, str(mine["key"]))
