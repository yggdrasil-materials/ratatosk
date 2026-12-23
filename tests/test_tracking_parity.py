"""Parity of peak tracking, redox pairing, capacity attribution and the coherence audit with the 1.9.0.75 notebook.

The notebook results in ``tests/resources/notebook/tracking`` were produced by the notebook's own code; see the
``README.md`` there.

Every test here runs only with the ``e2e`` marker, because everything tracked comes from fits, which reproduce exactly
only on a machine whose arithmetic matches the one the notebook results were made on; see the ``README.md`` of the
fitting results. Numbers are compared as ``parity`` compares them. P3 fits 430 half-cycles first.
"""

from __future__ import annotations

import gzip
import io as _io
import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest
from parity import assert_close, assert_table_matches

from ratatosk import (
    assessment,
    classes,
    detection,
    integrity,
    io,
    peak_fitting,
    preprocess,
    tracking,
)

BASE_DIR = Path.cwd()
NOTEBOOK_RESULTS = BASE_DIR / "tests" / "resources" / "notebook" / "tracking"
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
        if isinstance(o, set):
            return sorted(o, key=repr)
        if isinstance(o, tuple):
            return list(o)
        return repr(o)

    return json.loads(json.dumps(value, default=default, sort_keys=True))


def _keyed(mapping: dict[Any, Any]) -> dict[str, Any]:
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


def _csv(frame: pd.DataFrame) -> str:
    """
    Write a table as the notebook results were written.

    Parameters
    ----------
    frame : pd.DataFrame
        The table.

    Returns
    -------
    str
        Its CSV text, without the index.
    """
    buffer = _io.StringIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue()


class Tracked(NamedTuple):
    """One test file taken through Cell 11 by the package."""

    tables: dict[str, str]
    summary: dict[str, Any]


def _track(name: str) -> Tracked:
    """
    Take a test file through every processing stage, tracking last.

    Parameters
    ----------
    name : str
        The test file, a key of ``CELLS``.

    Returns
    -------
    Tracked
        The four tables as CSV and everything else as JSON-shaped values.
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
    assessed = assessment.run(dataset, preprocessed.signals, fitted, verbose=False)
    stage = tracking.run(
        dataset, preprocessed, checked, found, fitted, assessed, verbose=False
    )
    tracked, pairs = stage.tracking, stage.delta_v
    summary = {
        "retention_pct": stage.retention_pct,
        "low_fidelity": stage.low_fidelity,
        "area_growth": stage.area_growth,
        "tracking": {
            "summary": _keyed(tracked.summary),
            "reference_cycle": tracked.reference_cycle,
            "ghost_peaks": tracked.ghost_peaks,
            "tolerance_mV": tracked.tolerance_mV,
            "capacity_retention_pct": tracked.capacity_retention_pct,
            "integral_fidelity": tracked.integral_fidelity,
            "summary_text": tracked.summary_text(),
            "reference_peaks": {
                k: (
                    v["voltage"].tolist()
                    if hasattr(v, "columns") and "voltage" in v
                    else repr(v)
                )
                for k, v in tracked.reference_peaks.items()
            },
        },
        "delta_v": {
            "pairs": pairs.pairs,
            "changes": pairs.changes,
            "windows": pairs.windows,
            "summary_text": pairs.summary_text(),
        },
        "attribution": _keyed(stage.attribution),
    }
    tables = {
        "parameters.csv": _csv(stage.parameters),
        "tracked.csv": _csv(tracked.tracked_df),
        "delta_v.csv": _csv(pairs.df),
        "coherence.csv": _csv(stage.coherence),
    }
    return Tracked(tables, _plain(summary))


def _read(name: str, file: str) -> str:
    """
    Read a notebook result, compressed or not.

    Parameters
    ----------
    name : str
        The test file.
    file : str
        The result's name; the large P3 files are stored gzipped beside it.

    Returns
    -------
    str
        Its text.
    """
    path = NOTEBOOK_RESULTS / name / file
    if path.exists():
        return path.read_text(encoding="utf-8")
    with gzip.open(path.with_name(file + ".gz"), "rt", encoding="utf-8") as handle:
        return handle.read()


@pytest.fixture(scope="module", name="tracked")
def fixture_tracked() -> dict[str, Tracked]:
    """Each test file tracked on first use."""
    return {}


def _get(tracked: dict[str, Tracked], name: str) -> Tracked:
    """
    Track a test file once per module.

    Parameters
    ----------
    tracked : dict[str, Tracked]
        The module's cache.
    name : str
        The test file.

    Returns
    -------
    Tracked
        Its tracking.
    """
    if name not in tracked:
        tracked[name] = _track(name)
    return tracked[name]


def _notebook(name: str) -> dict[str, Any]:
    """
    Read a test file's notebook summary.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    dict[str, Any]
        Its ``tracking.json``.
    """
    return json.loads(_read(name, "tracking.json"))


@pytest.mark.parametrize("name", PARAMS)
@pytest.mark.parametrize(
    "table", ["parameters.csv", "tracked.csv", "delta_v.csv", "coherence.csv"]
)
def test_tables(name: str, table: str, tracked: dict[str, Tracked]) -> None:
    """The component, tracked-peak, redox-pair and coherence tables match the notebook's Cell 11."""
    ours = pd.read_csv(_io.StringIO(_get(tracked, name).tables[table]))
    assert_table_matches(ours, _read(name, table))


@pytest.mark.parametrize("name", PARAMS)
@pytest.mark.parametrize(
    "part",
    [
        "retention_pct",
        "low_fidelity",
        "area_growth",
        "tracking",
        "delta_v",
        "attribution",
    ],
)
def test_summary(name: str, part: str, tracked: dict[str, Tracked]) -> None:
    """The retention, flags, tracking summary, redox pairs and attribution match the notebook's."""
    assert_close(_get(tracked, name).summary[part], _notebook(name)[part], part)
