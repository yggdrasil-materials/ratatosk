"""Tests of the preprocessing stage, ``ratatosk.preprocess``."""

# pylint: disable=protected-access

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from ratatosk import classes, preprocess

if TYPE_CHECKING:
    from collections.abc import Callable


def _rows(cycle: int, step: str, voltage: np.ndarray) -> list[dict[str, object]]:
    """
    Build the record rows of one half-cycle for ``make_dataset``.

    Parameters
    ----------
    cycle : int
        Cycle number.
    step : str
        ``Charge`` or ``Discharge``.
    voltage : np.ndarray
        Voltage of each record.

    Returns
    -------
    list[dict[str, object]]
        One dict per record, with capacity rising evenly to 100 mAh/g.
    """
    capacity = np.linspace(0.0, 100.0, voltage.size)
    q_col, other = (
        ("Charge_Capacity", "Discharge_Capacity")
        if step == "Charge"
        else ("Discharge_Capacity", "Charge_Capacity")
    )
    sign = 1.0 if step == "Charge" else -1.0
    return [
        {
            "Cycle": cycle,
            "Step": step,
            "Voltage": float(v),
            q_col: float(q),
            other: 0.0,
            "dQ/dV": 100.0 * sign,
            "Current(A)": 0.001 * sign,
        }
        for v, q in zip(voltage, capacity, strict=True)
    ]


def _cell(
    make_dataset: Callable[..., classes.Dataset], **kwargs: object
) -> classes.Dataset:
    """
    Build a two-cycle dataset swept between 3.0 and 4.0 V, 200 records per half-cycle.

    Parameters
    ----------
    make_dataset : Callable[..., classes.Dataset]
        The ``make_dataset`` fixture.
    **kwargs : object
        Passed on to ``Dataset``.

    Returns
    -------
    classes.Dataset
        The dataset.
    """
    up = np.linspace(3.0, 4.0, 200)
    rows: list[dict[str, object]] = []
    for cycle in (1, 2):
        rows += _rows(cycle, "Charge", up) + _rows(cycle, "Discharge", up[::-1])
    return make_dataset(rows, **kwargs)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        pytest.param({}, {}, id="nothing set"),
        pytest.param(
            {"smoothing_window": "auto", "polyorder": 3, "spike_window_size": 5},
            {},
            id="defaults",
        ),
        pytest.param(
            {"smoothing_window": "AUTO", "rebin_width_mV": None}, {}, id="auto and None"
        ),
        pytest.param(
            {"smoothing_window": 7, "polyorder": 2},
            {"smoothing_window": 7, "polyorder": 2},
            id="set",
        ),
        pytest.param(
            {"histogram_bin_mV": 3.0, "unknown": 1},
            {"histogram_bin_mV": 3.0},
            id="unknown key ignored",
        ),
    ],
)
def test_explicit(values: dict[str, object], expected: dict[str, object]) -> None:
    assert preprocess._explicit(values) == expected


def test_operator_overrides_none(make_dataset: Callable[..., classes.Dataset]) -> None:
    assert not preprocess.operator_overrides(_cell(make_dataset))


def test_operator_overrides(make_dataset: Callable[..., classes.Dataset]) -> None:
    parameters = classes.Parameters()
    parameters.figure.histogram_bin_mv = 3.0
    parameters.figure.histogram_smooth_bins = 2
    dataset = _cell(
        make_dataset,
        smoothing_window=7,
        polyorder=2,
        rebin_width_mv=4,
        second_smooth_window=9,
        spike=classes.Spike(removal="off", threshold_multiplier=4.0, window_size=7),
        parameters=parameters,
    )
    assert preprocess.operator_overrides(dataset) == {
        "smoothing_window": 7,
        "polyorder": 2,
        "spike_removal": "off",
        "spike_window_size": 7,
        "spike_threshold_multiplier": 4.0,
        "rebin_width_mV": 4,
        "second_smooth_window": 9,
        "histogram_bin_mV": 3.0,
        "histogram_smooth_bins": 2,
    }
