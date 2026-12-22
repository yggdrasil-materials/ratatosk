"""Parity of the quality stage, closure and integral fidelity, with the 1.9.0.75 notebook.

The notebook results in ``tests/resources/notebook/quality`` were produced by the notebook's own code; see the
``README.md`` there. Checked for each test file: the half-cycles sampled, every closure interval, the integral fidelity
of every half-cycle, and the two report blocks, from ``assessment.run`` called as the pipeline calls it.

Every test here runs only with the ``e2e`` marker, because the closure intervals come from fits, which reproduce
exactly only on a machine whose arithmetic matches the one the notebook results were made on; see the ``README.md`` of
the fitting results. Numbers are compared as ``parity`` compares them. P3 fits 430 half-cycles first.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest
from parity import assert_close

from ratatosk import (
    assessment,
    classes,
    detection,
    integrity,
    io,
    peak_fitting,
    preprocess,
    quality,
)

BASE_DIR = Path.cwd()
NOTEBOOK_RESULTS = BASE_DIR / "tests" / "resources" / "notebook" / "quality"
XLS = BASE_DIR / "tests" / "resources" / "xls"
CELLS = {
    "mnc111": (XLS / "JQ_MNC111_3-4.5V_0.1C_B_08052026.xlsx", 278.0),
    "p3": (XLS / "JQ-P3-NaNiMnO2-35_-2-4.2V-0.1C-A-20062025.xlsx", 160.0),
}
PARAMS = list(CELLS)

pytestmark = pytest.mark.e2e


def _plain(value: Any) -> Any:
    """
    Convert a value to what JSON makes of it, as the notebook results were written.

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    Any
        The value after a JSON round trip, with the generator's conversions.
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


class Assessed(NamedTuple):
    """One test file taken through Cell 10 by the package."""

    sampled: list[Any]
    closure: list[Any]
    fidelity: dict[str, float]
    describe_partition: str
    describe_fidelity: str


def _assess(name: str) -> Assessed:
    """
    Take a test file through the stages up to fitting, then through the quality stage, as the pipeline does.

    Parameters
    ----------
    name : str
        The test file, a key of ``CELLS``.

    Returns
    -------
    Assessed
        Everything Cell 10 produces.
    """
    path, theoretical = CELLS[name]
    parameters = classes.Parameters()
    parameters.theoretical_capacity.mah_g = theoretical
    dataset = io.load_data(path, parameters)
    assert dataset is not None
    preprocessed = preprocess.run(dataset)
    checked = integrity.run(dataset, preprocessed.signals, preprocessed.window)
    found = detection.run(dataset, preprocessed, checked, verbose=False).detection
    fitted = peak_fitting.run(dataset, preprocessed, checked, found, verbose=False)
    result = assessment.run(dataset, preprocessed.signals, fitted, verbose=False)
    return Assessed(
        _plain(sorted([list(k) for k in result.sampled])),
        _plain(result.closure),
        {f"{c}|{s}": v for (c, s), v in sorted(result.fidelity.items())},
        quality.describe_partition(result.closure),
        quality.describe_fidelity(result.fidelity),
    )


@pytest.fixture(scope="module", name="assessed")
def fixture_assessed() -> dict[str, Assessed]:
    """Each test file assessed on first use."""
    return {}


def _get(assessed: dict[str, Assessed], name: str) -> Assessed:
    """
    Assess a test file once per module.

    Parameters
    ----------
    assessed : dict[str, Assessed]
        The module's cache.
    name : str
        The test file.

    Returns
    -------
    Assessed
        Its assessment.
    """
    if name not in assessed:
        assessed[name] = _assess(name)
    return assessed[name]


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
    return json.loads(
        (NOTEBOOK_RESULTS / name / "quality.json").read_text(encoding="utf-8")
    )


@pytest.mark.parametrize("name", PARAMS)
def test_closure(name: str, assessed: dict[str, Assessed]) -> None:
    """The sampled half-cycles and their closure intervals match the notebook's Cell 10."""
    ours, notebook = _get(assessed, name), _notebook(name)
    assert notebook["closure_sample"] == quality.CLOSURE_SAMPLE_DEFAULT
    assert ours.sampled == notebook["sampled"]
    assert_close(ours.closure, notebook["closure"], "closure")


@pytest.mark.parametrize("name", PARAMS)
def test_fidelity(name: str, assessed: dict[str, Assessed]) -> None:
    """Every half-cycle's integral fidelity matches the notebook's."""
    ours, notebook = _get(assessed, name), _notebook(name)
    assert_close(ours.fidelity, notebook["fidelity"], "fidelity")


@pytest.mark.parametrize("name", PARAMS)
def test_reports(name: str, assessed: dict[str, Assessed]) -> None:
    """The closure and fidelity reports match the notebook's, word for word."""
    ours, notebook = _get(assessed, name), _notebook(name)
    assert ours.describe_partition == notebook["describe_partition"]
    assert ours.describe_fidelity == notebook["describe_fidelity"]
