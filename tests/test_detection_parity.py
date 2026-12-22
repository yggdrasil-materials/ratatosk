"""Parity of peak detection with the 1.9.0.75 notebook.

The notebook results in ``tests/resources/notebook/detection`` were produced by the notebook's own code; see the
``README.md`` there. Both test files are checked: every detected peak of every half-cycle, and the reference cycle with
its reason and severity. Numbers are compared as ``parity`` compares them: to within its tolerance, because the curves
the peaks are found on round differently from one CPU to another.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest
from parity import assert_close, assert_table_matches

from ratatosk import classes, cycling, detect, detection, integrity, io, preprocess

BASE_DIR = Path.cwd()
NOTEBOOK_RESULTS = BASE_DIR / "tests" / "resources" / "notebook" / "detection"
XLS = BASE_DIR / "tests" / "resources" / "xls"
CELLS = {
    "mnc111": (XLS / "JQ_MNC111_3-4.5V_0.1C_B_08052026.xlsx", 278.0),
    "p3": (XLS / "JQ-P3-NaNiMnO2-35_-2-4.2V-0.1C-A-20062025.xlsx", 160.0),
}


class Cell(NamedTuple):
    """One test file taken through the preprocessing and integrity stages, as the notebook does before Cell 8."""

    dataset: classes.Dataset
    preprocessed: preprocess.PreprocessResult
    checked: integrity.IntegrityResult
    notebook_results: dict[str, Any]


@pytest.fixture(scope="module", name="cells")
def fixture_cells() -> dict[str, Cell]:
    """Each test file preprocessed and checked, with its summary of notebook results."""
    out = {}
    for name, (path, theoretical) in CELLS.items():
        parameters = classes.Parameters()
        parameters.theoretical_capacity.mah_g = theoretical
        dataset = io.load_data(path, parameters)
        assert dataset is not None
        preprocessed = preprocess.run(dataset)
        checked = integrity.run(dataset, preprocessed.signals, preprocessed.window)
        notebook_results = json.loads(
            (NOTEBOOK_RESULTS / name / "detection.json").read_text(encoding="utf-8")
        )
        out[name] = Cell(dataset, preprocessed, checked, notebook_results)
    return out


def _peaks_table(peaks: dict[tuple[int, str], pd.DataFrame]) -> pd.DataFrame:
    """
    Collect every half-cycle's peaks in one table, as the notebook results were written.

    Parameters
    ----------
    peaks : dict[tuple[int, str], pd.DataFrame]
        Detected peaks keyed by ``(cycle, step)``.

    Returns
    -------
    pd.DataFrame
        The peaks, with ``cycle`` and ``step`` columns first, in key order.
    """
    frames = []
    for (cycle, step), found in sorted(peaks.items()):
        if found is None or found.empty:
            continue
        frame = found.copy()
        frame.insert(0, "step", step)
        frame.insert(0, "cycle", cycle)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _efficiency(cell: Cell) -> dict[int, float]:
    """
    Calculate the coulombic efficiency per cycle that Cell 8 reads from the Cell 6a cycling table.

    Parameters
    ----------
    cell : Cell
        The test file.

    Returns
    -------
    dict[int, float]
        CE in percent by cycle, for every cycle with a finite CE that is not a half-cycle the fit skips.
    """
    table = cycling.delivered_capacity(cell.dataset.df)
    ce = cycling.coulombic_efficiency(
        table["Discharge_mAh_g"], table["Charge_mAh_g"]
    ).to_numpy()
    skipped = {cycle for cycle, _ in cell.checked.not_measurements}
    return {
        int(cycle): float(value)
        for cycle, value in zip(table["Cycle"], ce, strict=True)
        if int(cycle) not in skipped and np.isfinite(value)
    }


def _notebook_csv(name: str) -> str:
    """
    Read the notebook's table of detected peaks.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    str
        Its CSV text.
    """
    return (NOTEBOOK_RESULTS / name / "detected_peaks.csv").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", CELLS)
def test_inputs(name: str, cells: dict[str, Cell]) -> None:
    """The efficiency and the half-cycles that are not measurements are the notebook's."""
    cell = cells[name]
    assert (
        sorted([list(k) for k in cell.checked.not_measurements])
        == cell.notebook_results["not_measurements"]
    )
    ours = {str(cycle): value for cycle, value in _efficiency(cell).items()}
    assert_close(ours, cell.notebook_results["efficiency"], "efficiency")


@pytest.mark.parametrize("name", CELLS)
def test_detect_all(name: str, cells: dict[str, Cell]) -> None:
    """The detected peaks, reference cycle and skipped half-cycles match the notebook's Cell 8."""
    cell = cells[name]
    spec = detect.detect_spec_for_profile(cell.preprocessed.profile)
    found = detect.detect_all(
        cell.preprocessed.signals,
        name=str(cell.dataset.name),
        spec=spec,
        integrity=cell.checked.band,
        efficiency=_efficiency(cell),
        verbose=True,
    )
    assert_table_matches(_peaks_table(found.peaks), _notebook_csv(name))
    expected = cell.notebook_results
    assert found.reference_cycle == expected["reference_cycle"]
    assert found.reference_reason == expected["reference_reason"]
    assert found.reference_severity == expected["reference_severity"]
    assert {f"{c}|{s}": v for (c, s), v in sorted(found.skipped.items())} == expected[
        "skipped"
    ]


@pytest.mark.parametrize("name", CELLS)
def test_run(name: str, cells: dict[str, Cell]) -> None:
    """The stage, as the pipeline calls it, reproduces Cell 8: efficiency, parameters, peaks and reference cycle."""
    cell = cells[name]
    result = detection.run(cell.dataset, cell.preprocessed, cell.checked, verbose=False)
    expected = cell.notebook_results
    assert result.overrides == expected["detection_overrides"]
    assert result.efficiency == _efficiency(cell)
    assert_close(
        {str(cycle): value for cycle, value in result.efficiency.items()},
        expected["efficiency"],
        "efficiency",
    )
    assert result.spec.as_dict() == expected["spec"]
    assert_table_matches(_peaks_table(result.detection.peaks), _notebook_csv(name))
    assert (
        result.detection.reference_cycle,
        result.detection.reference_reason,
        result.detection.reference_severity,
    ) == (
        expected["reference_cycle"],
        expected["reference_reason"],
        expected["reference_severity"],
    )
