"""Parity of the closure and integral fidelity with the 1.9.0.75 notebook.

The notebook results in ``tests/resources/notebook/quality`` were produced by the notebook's own code; see the
``README.md`` there. Checked for each test file: the half-cycles sampled, every closure interval, the integral fidelity
of every half-cycle, and the two report blocks. P3 fits 430 half-cycles first, so it runs only with the ``e2e`` marker.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest

from ratatosk import (
    classes,
    detection,
    fitting,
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
PARAMS = [pytest.param("mnc111"), pytest.param("p3", marks=pytest.mark.e2e)]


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
    Take a test file through the stages up to fitting, then assess it as Cell 10 does.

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
    keys = [job[3] for job in fitted.jobs]
    sample = set(quality.sample_half_cycles(keys, n=quality.CLOSURE_SAMPLE_DEFAULT))
    closure = quality.assess_closure(
        [job for job in fitted.jobs if job[3] in sample], verbose=False
    )
    fitting.release_workers()
    fidelity = {
        key: quality.integral_fidelity(sig.voltage, sig.dqdv, sig.capacity)
        for key, sig in preprocessed.signals.items()
        if sig.voltage.size
    }
    return Assessed(
        _plain(sorted([list(k) for k in sample])),
        _plain(closure),
        {f"{c}|{s}": v for (c, s), v in sorted(fidelity.items())},
        quality.describe_partition(closure),
        quality.describe_fidelity(fidelity),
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


def _same(ours: object, notebook: object) -> bool:
    """
    Compare two JSON-shaped values exactly, NaN included.

    Parameters
    ----------
    ours : object
        The package's value.
    notebook : object
        The notebook's.

    Returns
    -------
    bool
        Whether they write the same JSON.
    """
    return json.dumps(ours, sort_keys=True) == json.dumps(notebook, sort_keys=True)


@pytest.mark.parametrize("name", PARAMS)
def test_closure(name: str, assessed: dict[str, Assessed]) -> None:
    ours, notebook = _get(assessed, name), _notebook(name)
    assert notebook["closure_sample"] == quality.CLOSURE_SAMPLE_DEFAULT
    assert ours.sampled == notebook["sampled"]
    assert _same(ours.closure, notebook["closure"])


@pytest.mark.parametrize("name", PARAMS)
def test_fidelity(name: str, assessed: dict[str, Assessed]) -> None:
    ours, notebook = _get(assessed, name), _notebook(name)
    assert _same(ours.fidelity, notebook["fidelity"])


@pytest.mark.parametrize("name", PARAMS)
def test_reports(name: str, assessed: dict[str, Assessed]) -> None:
    ours, notebook = _get(assessed, name), _notebook(name)
    assert ours.describe_partition == notebook["describe_partition"]
    assert ours.describe_fidelity == notebook["describe_fidelity"]
