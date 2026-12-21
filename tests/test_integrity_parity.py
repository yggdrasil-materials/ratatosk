"""Parity of the cycle-integrity checks with the 1.9.0.75 notebook.

The notebook results in ``tests/resources/notebook/integrity`` were produced by the notebook's own code; see the
``README.md`` there. Both test files are checked: MNC111 (an export caught mid half-cycle) and P3 (anomalous
half-cycles, charge beyond the theoretical capacity and a cell that dies at cycle 128).

Numbers are compared as ``parity`` compares them: to within its tolerance, because the sums behind them round
differently from one CPU to another.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from notebook_results import (
    CELLS,
    NOTEBOOK_RESULTS,
    checked,
    loaded,
    plain,
    preprocessed,
    read_json,
    read_text,
)
from parity import ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE, assert_table_matches

from ratatosk import analyse

STAGE = "integrity"


def _notebook(name: str) -> dict[str, Any]:
    """
    Read a test file's summary of notebook results.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    dict[str, Any]
        Its ``integrity.json``.
    """
    return read_json(STAGE, name, "integrity.json")


@pytest.mark.parametrize("name", CELLS)
def test_integrity_report(name: str) -> None:
    """The integrity report and every half-cycle's band match the notebook's Cell 5."""
    before = preprocessed(name)
    report, band = analyse.integrity_report(
        before.signals,
        window=before.window,
        filename=str(loaded(name).name),
        verbose=True,
        theoretical_mAh_g=CELLS[name][1],
    )
    assert_table_matches(report, read_text(STAGE, name, "integrity_report.csv"))
    for cycle, step, expected in zip(
        report["cycle"], report["step"], report["band"], strict=True
    ):
        assert band(int(cycle), str(step)) == expected
    assert band(10_000, "Charge") == "unknown"


@pytest.mark.parametrize("name", CELLS)
def test_termination(name: str) -> None:
    """The termination check, early terminations and half-cycles in progress match the notebook's."""
    dataset = loaded(name)
    table = analyse.termination_check(dataset)
    assert_table_matches(table, read_text(STAGE, name, "termination_check.csv"))
    early = analyse.early_terminations(dataset, checked=table)
    assert_table_matches(early, read_text(STAGE, name, "early_terminations.csv"))
    keys, reason = analyse.half_cycles_in_progress(dataset, checked=table)
    assert sorted([list(k) for k in keys]) == _notebook(name)["in_progress"]
    assert reason == _notebook(name)["in_progress_reason"]


@pytest.mark.parametrize("name", CELLS)
def test_last_useful_cycle(name: str) -> None:
    """The last useful cycle and the reason for it match the notebook's."""
    last, reason = analyse.last_useful_cycle(
        {k: s.capacity for k, s in preprocessed(name).signals.items()}
    )
    assert last == _notebook(name)["last_useful_cycle"]
    assert reason == _notebook(name)["last_useful_reason"]


@pytest.mark.parametrize("name", CELLS)
def test_cell_integrity_verdict(name: str) -> None:
    """The cell verdict on the notebook's own integrity table matches the notebook's verdict."""
    report = pd.read_csv(NOTEBOOK_RESULTS / STAGE / name / "integrity_report.csv")
    verdict = analyse.cell_integrity_verdict(report)
    expected = _notebook(name)["cell_integrity_verdict"]
    mine = plain(verdict)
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
def test_integrity_stage(name: str) -> None:
    """The integrity stage, run on a Dataset carrying its theoretical capacity, reproduces the notebook's Cell 5."""
    result, expected = checked(name), _notebook(name)
    assert_table_matches(result.report, read_text(STAGE, name, "integrity_report.csv"))
    assert_table_matches(
        result.termination, read_text(STAGE, name, "termination_check.csv")
    )
    assert_table_matches(
        result.early_terminations, read_text(STAGE, name, "early_terminations.csv")
    )
    assert sorted([list(k) for k in result.in_progress]) == expected["in_progress"]
    assert result.in_progress_reason == expected["in_progress_reason"]
    assert result.last_useful_cycle == expected["last_useful_cycle"]
    assert result.last_useful_reason == expected["last_useful_reason"]
    assert result.fit_limit == expected["last_useful_cycle"]
    assert result.not_measurements == {tuple(k) for k in expected["in_progress"]}
