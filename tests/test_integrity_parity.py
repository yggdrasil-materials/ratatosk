"""Parity of the cycle-integrity checks with the 1.9.0.75 notebook.

The notebook results in ``tests/resources/notebook/integrity`` were produced by the notebook's own code; see the
``README.md`` there. Both test files are checked: MNC111 (an export caught mid half-cycle) and P3 (anomalous
half-cycles, charge beyond the theoretical capacity and a cell that dies at cycle 128).

Numbers are compared to within ``ABSOLUTE_TOLERANCE``, as the preprocessing parity tests compare them, because the sums
behind them round differently from one CPU to another. Everything else is compared exactly. Tables are compared as
values read from CSV rather than as CSV text, which also keeps Windows line endings out of the comparison.
"""

from __future__ import annotations

import io as _io
import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest

from ratatosk import analyse, classes, integrity, io, signal

BASE_DIR = Path.cwd()
NOTEBOOK_RESULTS = BASE_DIR / "tests" / "resources" / "notebook" / "integrity"
XLS = BASE_DIR / "tests" / "resources" / "xls"
CELLS = {
    "mnc111": (XLS / "JQ_MNC111_3-4.5V_0.1C_B_08052026.xlsx", 278.0),
    "p3": (XLS / "JQ-P3-NaNiMnO2-35_-2-4.2V-0.1C-A-20062025.xlsx", 160.0),
}
RELATIVE_TOLERANCE = 0
ABSOLUTE_TOLERANCE = 1e-9


class Cell(NamedTuple):
    """One test file loaded and preprocessed as the notebook does before Cell 5."""

    dataset: classes.Dataset
    signals: dict[tuple[int, str], signal.HalfCycleSignal]
    window: tuple[float, float]
    theoretical: float
    notebook_results: dict[str, Any]


@pytest.fixture(scope="module", name="cells")
def fixture_cells() -> dict[str, Cell]:
    """Each test file's dataset, histogram-path signals, window and summary of notebook results."""
    out = {}
    for name, (path, theoretical) in CELLS.items():
        dataset = io.load_data(path, classes.Parameters())
        assert dataset is not None
        params = signal.auto_preprocess_params(
            signal.classify_dqdv_profile(dataset.df, filename=name)
        )
        params["dqdv_method"] = "histogram"
        window = signal.voltage_window(dataset)
        keys = dataset._half_cycle_keys_fn()  # pylint: disable=protected-access
        signals = {
            k: signal.half_cycle_report(dataset, k[0], k[1], params, window=window)
            for k in keys
        }
        notebook_results = json.loads(
            (NOTEBOOK_RESULTS / name / "integrity.json").read_text(encoding="utf-8")
        )
        out[name] = Cell(dataset, signals, window, theoretical, notebook_results)
    return out


def _assert_matches_notebook(frame: pd.DataFrame, name: str, file: str) -> None:
    """
    Check a table against the notebook's CSV of it, numbers to within ``ABSOLUTE_TOLERANCE`` and the rest exactly.

    Both are read as CSV, so the table is compared with what the notebook wrote rather than with how this platform
    writes a CSV.

    Parameters
    ----------
    frame : pd.DataFrame
        The package's table.
    name : str
        Cell folder.
    file : str
        File name of the notebook's table.
    """
    ours = pd.read_csv(_io.StringIO(frame.to_csv(index=False)))
    notebook = pd.read_csv(NOTEBOOK_RESULTS / name / file)
    pd.testing.assert_frame_equal(
        ours,
        notebook,
        check_exact=False,
        rtol=RELATIVE_TOLERANCE,
        atol=ABSOLUTE_TOLERANCE,
    )


@pytest.mark.parametrize("name", CELLS)
def test_integrity_report(name: str, cells: dict[str, Cell]) -> None:
    """The integrity report and every half-cycle's band match the notebook's Cell 5."""
    cell = cells[name]
    report, band = analyse.integrity_report(
        cell.signals,
        window=cell.window,
        filename=str(cell.dataset.name),
        verbose=True,
        theoretical_mAh_g=cell.theoretical,
    )
    _assert_matches_notebook(report, name, "integrity_report.csv")
    for cycle, step, expected in zip(
        report["cycle"], report["step"], report["band"], strict=True
    ):
        assert band(int(cycle), str(step)) == expected
    assert band(10_000, "Charge") == "unknown"


@pytest.mark.parametrize("name", CELLS)
def test_termination(name: str, cells: dict[str, Cell]) -> None:
    """The termination check, early terminations and half-cycles in progress match the notebook's."""
    cell = cells[name]
    checked = analyse.termination_check(cell.dataset)
    _assert_matches_notebook(checked, name, "termination_check.csv")
    _assert_matches_notebook(
        analyse.early_terminations(cell.dataset, checked=checked),
        name,
        "early_terminations.csv",
    )
    keys, reason = analyse.half_cycles_in_progress(cell.dataset, checked=checked)
    assert sorted([list(k) for k in keys]) == cell.notebook_results["in_progress"]
    assert reason == cell.notebook_results["in_progress_reason"]


@pytest.mark.parametrize("name", CELLS)
def test_last_useful_cycle(name: str, cells: dict[str, Cell]) -> None:
    """The last useful cycle and the reason for it match the notebook's."""
    cell = cells[name]
    last, reason = analyse.last_useful_cycle(
        {k: s.capacity for k, s in cell.signals.items()}
    )
    assert last == cell.notebook_results["last_useful_cycle"]
    assert reason == cell.notebook_results["last_useful_reason"]


@pytest.mark.parametrize("name", CELLS)
def test_cell_integrity_verdict(name: str) -> None:
    """The cell verdict on the notebook's own integrity table matches the notebook's verdict."""
    report = pd.read_csv(NOTEBOOK_RESULTS / name / "integrity_report.csv")
    verdict = analyse.cell_integrity_verdict(report)
    expected = json.loads(
        (NOTEBOOK_RESULTS / name / "integrity.json").read_text(encoding="utf-8")
    )["cell_integrity_verdict"]
    mine = json.loads(
        json.dumps(
            verdict, default=lambda o: list(o) if isinstance(o, tuple) else float(o)
        )
    )
    assert mine.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, float) and np.isnan(value):
            assert np.isnan(mine[key]), key
        elif isinstance(value, float):
            assert mine[key] == pytest.approx(
                value, rel=RELATIVE_TOLERANCE, abs=ABSOLUTE_TOLERANCE
            ), key
        else:
            assert mine[key] == value, key


@pytest.mark.parametrize("name", CELLS)
def test_integrity_stage(name: str, cells: dict[str, Cell]) -> None:
    """The integrity stage, run on a Dataset carrying its theoretical capacity, reproduces the notebook's Cell 5."""
    cell = cells[name]
    cell.dataset.theoretical_capacity.mah_g = cell.theoretical
    result = integrity.run(cell.dataset, cell.signals, cell.window)
    _assert_matches_notebook(result.report, name, "integrity_report.csv")
    _assert_matches_notebook(result.termination, name, "termination_check.csv")
    _assert_matches_notebook(result.early_terminations, name, "early_terminations.csv")
    assert (
        sorted([list(k) for k in result.in_progress])
        == cell.notebook_results["in_progress"]
    )
    assert result.in_progress_reason == cell.notebook_results["in_progress_reason"]
    assert result.last_useful_cycle == cell.notebook_results["last_useful_cycle"]
    assert result.last_useful_reason == cell.notebook_results["last_useful_reason"]
    assert result.fit_limit == cell.notebook_results["last_useful_cycle"]
    assert result.not_measurements == {
        tuple(k) for k in cell.notebook_results["in_progress"]
    }
