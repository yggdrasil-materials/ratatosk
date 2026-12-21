"""Parity of peak tracking, redox pairing, capacity attribution and the coherence audit with the 1.9.0.75 notebook.

The notebook results in ``tests/resources/notebook/tracking`` were produced by the notebook's own code; see the
``README.md`` there. P3 fits 430 half-cycles first, so it runs only with the ``e2e`` marker.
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

from ratatosk import (
    analyse,
    assessment,
    classes,
    cycling,
    detection,
    integrity,
    io,
    peak_fitting,
    preprocess,
)

BASE_DIR = Path.cwd()
NOTEBOOK_RESULTS = BASE_DIR / "tests" / "resources" / "notebook" / "tracking"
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


def cycle_table(dataset: classes.Dataset) -> pd.DataFrame:
    """
    Build what Cell 11 reads of the Cell 6a cycling table: delivered capacity and the protocol-level incomplete flag.

    Parameters
    ----------
    dataset : classes.Dataset
        The dataset.

    Returns
    -------
    pd.DataFrame
        ``Cycle``, ``Discharge_mAh_g`` and ``Incomplete`` (a discharge missing or not positive).
    """
    table = cycling.delivered_capacity(dataset.df)
    discharge = pd.to_numeric(table["Discharge_mAh_g"], errors="coerce")
    table["Incomplete"] = (discharge.isna() | (discharge <= 0.0)).to_numpy()
    return table


class Tracked(NamedTuple):
    """One test file taken through Cell 11 by the package."""

    tables: dict[str, str]
    summary: dict[str, Any]


def _track(name: str) -> Tracked:
    """
    Take a test file through every processing stage before tracking, then track it as Cell 11 does.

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
    frame = analyse.parameters_frame(
        fitted.results, found, name=str(dataset.name), integrity=checked.report
    )
    tracking = analyse.track_peaks(frame, found, verbose=False)
    low = analyse.flag_low_fidelity(tracking, assessed.fidelity)
    retention = analyse.capacity_retention_pct(
        cycle_table(dataset), found.reference_cycle
    )
    growth = analyse.flag_area_growth(tracking, retention)
    pairs = analyse.delta_v(
        tracking,
        is_anode=dataset.labels_swapped,
        first_cycle=found.reference_cycle,
        verbose=False,
    )
    attribution = analyse.capacity_attribution(
        tracking,
        closure_intervals=assessed.intervals,
        unattributed=assessed.unattributed,
        verbose=False,
    )
    coherence = analyse.coherence_audit(
        frame,
        found,
        profile=preprocessed.profile["class"],
        verbose=False,
        rate_protocol=None,
    )
    summary = {
        "rate_protocol": None,
        "tracking_overrides": {},
        "retention_pct": retention,
        "low_fidelity": low,
        "area_growth": growth,
        "tracking": {
            "summary": _keyed(tracking.summary),
            "reference_cycle": tracking.reference_cycle,
            "ghost_peaks": tracking.ghost_peaks,
            "tolerance_mV": tracking.tolerance_mV,
            "capacity_retention_pct": tracking.capacity_retention_pct,
            "integral_fidelity": tracking.integral_fidelity,
            "summary_text": tracking.summary_text(),
            "reference_peaks": {
                k: (
                    v["voltage"].tolist()
                    if hasattr(v, "columns") and "voltage" in v
                    else repr(v)
                )
                for k, v in tracking.reference_peaks.items()
            },
        },
        "delta_v": {
            "pairs": pairs.pairs,
            "changes": pairs.changes,
            "windows": pairs.windows,
            "summary_text": pairs.summary_text(),
        },
        "attribution": _keyed(attribution),
    }
    tables = {
        "parameters.csv": _csv(frame),
        "tracked.csv": _csv(tracking.tracked_df),
        "delta_v.csv": _csv(pairs.df),
        "coherence.csv": _csv(coherence),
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
@pytest.mark.parametrize(
    "table", ["parameters.csv", "tracked.csv", "delta_v.csv", "coherence.csv"]
)
def test_tables(name: str, table: str, tracked: dict[str, Tracked]) -> None:
    assert _get(tracked, name).tables[table] == _read(name, table)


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
    assert _same(_get(tracked, name).summary[part], _notebook(name)[part])
