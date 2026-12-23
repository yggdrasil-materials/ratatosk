"""Parity of peak detection with the 1.9.0.75 notebook.

The notebook results in ``tests/resources/notebook/detection`` were produced by the notebook's own code; see the
``README.md`` there. Both test files are checked: every detected peak of every half-cycle, and the reference cycle with
its reason and severity. Numbers are compared as ``parity`` compares them: to within its tolerance, because the curves
the peaks are found on round differently from one CPU to another.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from notebook_results import (
    CELLS,
    checked,
    detected,
    loaded,
    preprocessed,
    read_json,
    read_text,
)
from parity import assert_close, assert_table_matches

from ratatosk import cycling, detect

STAGE = "detection"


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
        Its ``detection.json``.
    """
    return read_json(STAGE, name, "detection.json")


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


def _efficiency(name: str) -> dict[int, float]:
    """
    Calculate the coulombic efficiency per cycle that Cell 8 reads from the Cell 6a cycling table.

    Parameters
    ----------
    name : str
        The test file.

    Returns
    -------
    dict[int, float]
        CE in percent by cycle, for every cycle with a finite CE that is not a half-cycle the fit skips.
    """
    table = cycling.delivered_capacity(loaded(name).df)
    ce = cycling.coulombic_efficiency(
        table["Discharge_mAh_g"], table["Charge_mAh_g"]
    ).to_numpy()
    skipped = {cycle for cycle, _ in checked(name).not_measurements}
    return {
        int(cycle): float(value)
        for cycle, value in zip(table["Cycle"], ce, strict=True)
        if int(cycle) not in skipped and np.isfinite(value)
    }


@pytest.mark.parametrize("name", CELLS)
def test_inputs(name: str) -> None:
    """The efficiency and the half-cycles that are not measurements are the notebook's."""
    expected = _notebook(name)
    assert (
        sorted([list(k) for k in checked(name).not_measurements])
        == expected["not_measurements"]
    )
    ours = {str(cycle): value for cycle, value in _efficiency(name).items()}
    assert_close(ours, expected["efficiency"], "efficiency")


@pytest.mark.parametrize("name", CELLS)
def test_detect_all(name: str) -> None:
    """The detected peaks, reference cycle and skipped half-cycles match the notebook's Cell 8."""
    before = preprocessed(name)
    found = detect.detect_all(
        before.signals,
        name=str(loaded(name).name),
        spec=detect.detect_spec_for_profile(before.profile),
        integrity=checked(name).band,
        efficiency=_efficiency(name),
        verbose=True,
    )
    assert_table_matches(
        _peaks_table(found.peaks), read_text(STAGE, name, "detected_peaks.csv")
    )
    expected = _notebook(name)
    assert found.reference_cycle == expected["reference_cycle"]
    assert found.reference_reason == expected["reference_reason"]
    assert found.reference_severity == expected["reference_severity"]
    assert {f"{c}|{s}": v for (c, s), v in sorted(found.skipped.items())} == expected[
        "skipped"
    ]


@pytest.mark.parametrize("name", CELLS)
def test_run(name: str) -> None:
    """The stage, as the pipeline calls it, reproduces Cell 8: efficiency, parameters, peaks and reference cycle."""
    result, expected = detected(name), _notebook(name)
    assert result.overrides == expected["detection_overrides"]
    assert result.efficiency == _efficiency(name)
    assert_close(
        {str(cycle): value for cycle, value in result.efficiency.items()},
        expected["efficiency"],
        "efficiency",
    )
    assert result.spec.as_dict() == expected["spec"]
    assert_table_matches(
        _peaks_table(result.detection.peaks),
        read_text(STAGE, name, "detected_peaks.csv"),
    )
    assert (
        result.detection.reference_cycle,
        result.detection.reference_reason,
        result.detection.reference_severity,
    ) == (
        expected["reference_cycle"],
        expected["reference_reason"],
        expected["reference_severity"],
    )
