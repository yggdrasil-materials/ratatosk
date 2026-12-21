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
