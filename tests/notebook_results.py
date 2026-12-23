"""
What the parity tests share: the test files, their notebook results, and the stages run once per test session.

The notebook results under ``tests/resources/notebook/<stage>`` were produced by the 1.9.0.75 notebook's own code; each
folder's ``README.md`` says how. The stages are run as the pipeline runs them, each on the results of the one before,
and each is run once however many parity modules read it.
"""

from __future__ import annotations

import gzip
import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ratatosk import (
    assessment,
    classes,
    detection,
    fitting,
    integrity,
    io,
    peak_fitting,
    preprocess,
    tracking,
)

BASE_DIR = Path.cwd()
NOTEBOOK_RESULTS = BASE_DIR / "tests" / "resources" / "notebook"
XLS = BASE_DIR / "tests" / "resources" / "xls"
CELLS = {
    "mnc111": (XLS / "JQ_MNC111_3-4.5V_0.1C_B_08052026.xlsx", 278.0),
    "p3": (XLS / "JQ-P3-NaNiMnO2-35_-2-4.2V-0.1C-A-20062025.xlsx", 160.0),
}
"""Each test file and the theoretical capacity it was run with, in mAh/g."""
FITTED = list(CELLS)
"""The test files for the stages after detection, whose parity modules run only with the ``e2e`` marker: their results
come from fits, which reproduce only where the arithmetic matches the machine the notebook results were made on."""


def read_text(stage: str, name: str, file: str) -> str:
    """
    Read a notebook result, stored as it is or gzipped beside it.

    Parameters
    ----------
    stage : str
        The stage's folder.
    name : str
        The test file, a key of ``CELLS``.
    file : str
        The result's name.

    Returns
    -------
    str
        Its text.
    """
    path = NOTEBOOK_RESULTS / stage / name / file
    if path.exists():
        return path.read_text(encoding="utf-8")
    with gzip.open(path.with_name(file + ".gz"), "rt", encoding="utf-8") as handle:
        return handle.read()


def read_json(stage: str, name: str, file: str) -> Any:
    """
    Read a notebook result written as JSON.

    Parameters
    ----------
    stage : str
        The stage's folder.
    name : str
        The test file, a key of ``CELLS``.
    file : str
        The result's name.

    Returns
    -------
    Any
        Its value.
    """
    return json.loads(read_text(stage, name, file))


def plain(value: Any) -> Any:
    """
    Convert a value to what JSON makes of it, as the notebook results were written.

    Parameters
    ----------
    value : Any
        The value.

    Returns
    -------
    Any
        The value after a JSON round trip, with the generators' conversions.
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
        if isinstance(o, set):
            return sorted(o, key=repr)
        if isinstance(o, tuple):
            return list(o)
        return repr(o)

    return json.loads(json.dumps(value, default=default, sort_keys=True))


def keyed(mapping: dict[Any, Any]) -> dict[str, Any]:
    """
    Write ``(cycle, step)`` keys as ``"cycle|step"``, as the notebook results were written.

    Parameters
    ----------
    mapping : dict[Any, Any]
        The mapping.

    Returns
    -------
    dict[str, Any]
        The same values under string keys.
    """
    return {
        (f"{k[0]}|{k[1]}" if isinstance(k, tuple) else str(k)): v
        for k, v in mapping.items()
    }


@cache
def loaded(name: str) -> classes.Dataset:
    """
    Load a test file with its theoretical capacity.

    Parameters
    ----------
    name : str
        The test file, a key of ``CELLS``.

    Returns
    -------
    classes.Dataset
        Its dataset.
    """
    path, theoretical = CELLS[name]
    parameters = classes.Parameters()
    parameters.theoretical_capacity.mah_g = theoretical
    dataset = io.load_data(path, parameters)
    assert dataset is not None
    return dataset


@cache
def preprocessed(name: str) -> preprocess.PreprocessResult:
    """
    Run the preprocessing stage on a test file.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    preprocess.PreprocessResult
        Its result.
    """
    return preprocess.run(loaded(name))


@cache
def checked(name: str) -> integrity.IntegrityResult:
    """
    Run the integrity stage on a test file.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    integrity.IntegrityResult
        Its result.
    """
    before = preprocessed(name)
    return integrity.run(loaded(name), before.signals, before.window)


@cache
def detected(name: str) -> detection.DetectionResult:
    """
    Run the detection stage on a test file.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    detection.DetectionResult
        Its result.
    """
    return detection.run(loaded(name), preprocessed(name), checked(name), verbose=False)


@cache
def fitted(name: str) -> peak_fitting.FittingResult:
    """
    Run the fitting stage on a test file.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    peak_fitting.FittingResult
        Its result.
    """
    result = peak_fitting.run(
        loaded(name),
        preprocessed(name),
        checked(name),
        detected(name).detection,
        verbose=False,
    )
    fitting.release_workers()
    return result


@cache
def assessed(name: str) -> assessment.AssessmentResult:
    """
    Run the quality stage on a test file.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    assessment.AssessmentResult
        Its result.
    """
    return assessment.run(
        loaded(name), preprocessed(name).signals, fitted(name), verbose=False
    )


@cache
def tracked(name: str) -> tracking.TrackingResult:
    """
    Run the tracking stage on a test file.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    tracking.TrackingResult
        Its result.
    """
    return tracking.run(
        loaded(name),
        preprocessed(name),
        checked(name),
        detected(name).detection,
        fitted(name),
        assessed(name),
        verbose=False,
    )


@cache
def recorded_fits(name: str) -> peak_fitting.FittingResult:
    """
    Read the notebook's own fits of a test file, so that what follows from them does not depend on the machine.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    peak_fitting.FittingResult
        A fitting result with the notebook's fits and nothing else.
    """
    results = read_json("fitting", name, "fit_results.json")
    return peak_fitting.FittingResult(
        results=[fit | {"key": tuple(fit["key"])} for fit in results]
    )


@cache
def recorded_tracking(name: str) -> tracking.TrackingResult:
    """
    Run the tracking stage on the notebook's own fits of a test file.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    tracking.TrackingResult
        Its result.
    """
    signals = preprocessed(name).signals
    closure = read_json("quality", name, "quality.json")["closure"]
    quality_of_fit = assessment.AssessmentResult(
        intervals={tuple(fit["key"]): (fit["lo"], fit["hi"]) for fit in closure},
        unattributed={tuple(fit["key"]): fit["unattributed"] for fit in closure},
        fidelity=assessment.fidelities(signals),
    )
    return tracking.run(
        loaded(name),
        preprocessed(name),
        checked(name),
        detected(name).detection,
        recorded_fits(name),
        quality_of_fit,
        verbose=False,
    )
