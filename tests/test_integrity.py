"""Tests of the cycle-integrity stage, ``ratatosk.integrity``."""

# pylint: disable=protected-access

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ratatosk import classes, integrity, signal

if TYPE_CHECKING:
    from collections.abc import Callable


def _cell(
    make_dataset: Callable[..., classes.Dataset],
    discharge: list[float],
    *,
    last_end: float = 3.0,
    **kwargs: object,
) -> tuple[
    classes.Dataset, dict[tuple[int, str], signal.HalfCycleSignal], tuple[float, float]
]:
    """
    Build a cell, one cycle per discharge capacity, and preprocess it as the stage expects.

    Each half-cycle sweeps 3.0-4.2 V in 40 records a second apart; the charge passes 100 mAh/g and the discharge the
    capacity given. The final discharge stops at ``last_end`` after half the time.

    Parameters
    ----------
    make_dataset : Callable[..., classes.Dataset]
        The ``make_dataset`` fixture.
    discharge : list[float]
        Discharge capacity of each cycle in mAh/g.
    last_end : float
        Voltage at which the final discharge stops.
    **kwargs : object
        Passed on to ``Dataset``.

    Returns
    -------
    tuple[classes.Dataset, dict[tuple[int, str], signal.HalfCycleSignal], tuple[float, float]]
        The dataset, its signals and the voltage window.
    """
    rows: list[dict[str, object]] = []
    for cycle, q_out in enumerate(discharge, 1):
        last = cycle == len(discharge)
        for step, start, stop, q in (
            ("Charge", 3.0, 4.2, 100.0),
            ("Discharge", 4.2, last_end if last else 3.0, q_out),
        ):
            n = 20 if last and step == "Discharge" and last_end != 3.0 else 40
            sign = 1.0 if step == "Charge" else -1.0
            rows += [
                {
                    "Cycle": cycle,
                    "Step": step,
                    "Voltage": float(v),
                    "Charge_Capacity": float(c) if step == "Charge" else 0.0,
                    "Discharge_Capacity": float(c) if step == "Discharge" else 0.0,
                    "dQ/dV": 50.0 * sign,
                    "Current(A)": 0.001 * sign,
                    "Time": float(t),
                }
                for t, (v, c) in enumerate(
                    zip(
                        np.linspace(start, stop, n), np.linspace(0.0, q, n), strict=True
                    )
                )
            ]
    dataset = make_dataset(rows, **kwargs)
    window = signal.voltage_window(dataset)
    params = signal.auto_preprocess_params({"class": "broad"})
    params["dqdv_method"] = "histogram"
    signals = {
        key: signal.half_cycle_report(dataset, key[0], key[1], params, window=window)
        for key in dataset._half_cycle_keys_fn()
    }
    return dataset, signals, window


def test_theoretical_capacity(make_dataset: Callable[..., classes.Dataset]) -> None:
    """The theoretical capacity is the dataset's own, and None when it was not given."""
    dataset, _signals, _window = _cell(make_dataset, [90.0] * 5)
    assert integrity.theoretical_capacity(dataset) is None
    dataset.theoretical_capacity.mah_g = 120.0
    assert integrity.theoretical_capacity(dataset) == 120.0


def test_termination_tolerance(make_dataset: Callable[..., classes.Dataset]) -> None:
    """The termination tolerance comes from the parameters, and None without any."""
    dataset, _signals, _window = _cell(make_dataset, [90.0] * 5)
    assert integrity.termination_tolerance(dataset) == 20.0
    dataset.parameters = None
    assert integrity.termination_tolerance(dataset) is None


def test_fit_limit_dies(make_dataset: Callable[..., classes.Dataset]) -> None:
    """Fitting stops at the last useful cycle when the cell dies, and the reason says when."""
    dataset, signals, _window = _cell(make_dataset, [90.0] * 6 + [0.5] * 4)
    last, reason, limit = integrity.fit_limit(
        dataset, {k: s.capacity for k, s in signals.items()}
    )
    assert (last, limit) == (6, 6)
    assert "from cycle 7" in reason


def test_fit_limit_fits_whole_record_when_asked(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """With stop_fitting_at_death off, the last useful cycle is found but the whole record is fitted."""
    dataset, signals, _window = _cell(
        make_dataset, [90.0] * 6 + [0.5] * 4, stop_fitting_at_death=False
    )
    last, _reason, limit = integrity.fit_limit(
        dataset, {k: s.capacity for k, s in signals.items()}
    )
    assert (last, limit) == (6, None)


def test_fit_limit_dead_cell_settings(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """The dead-cell capacity fraction and run length come from the dataset's parameters."""
    dataset, signals, _window = _cell(
        make_dataset,
        [90.0] * 6 + [40.0] * 4,
        dead_cell=classes.DeadCell(capacity_fraction=0.5, run=2),
    )
    assert (
        integrity.fit_limit(dataset, {k: s.capacity for k, s in signals.items()})[0]
        == 6
    )


def test_fit_limit_never_dies(make_dataset: Callable[..., classes.Dataset]) -> None:
    """A cell that never dies is fitted to the end of the record."""
    dataset, signals, _window = _cell(make_dataset, [90.0] * 6)
    last, reason, limit = integrity.fit_limit(
        dataset, {k: s.capacity for k, s in signals.items()}
    )
    assert (last, limit) == (None, None)
    assert reason.startswith("never fell below")


def test_run(make_dataset: Callable[..., classes.Dataset]) -> None:
    """
    The stage reports every half-cycle's integrity, which are in progress, and how far to fit.

    Charge beyond the theoretical capacity is banded, and the last half-cycle, caught by the export, is not a
    measurement.
    """
    dataset, signals, window = _cell(make_dataset, [90.0] * 6, last_end=3.6)
    dataset.theoretical_capacity.mah_g = 80.0
    result = integrity.run(dataset, signals, window)
    assert len(result.report) == 12
    assert set(result.report["band"]) == {"ANOMALOUS", "suspect"}
    assert result.band(1, "Charge") == "ANOMALOUS"
    assert result.in_progress == {(6, "Discharge")}
    assert result.in_progress_reason.startswith("cycle 6 Discharge ended at 3.6000 V")
    assert result.early_terminations.empty
    assert result.not_measurements == {(6, "Discharge")}
    assert result.last_useful_cycle is None
    assert result.fit_limit is None
    assert len(result.termination) == 12


def test_run_no_signals(make_dataset: Callable[..., classes.Dataset]) -> None:
    """Without any signals the stage reports nothing, and every half-cycle's band is unknown."""
    dataset, _signals, window = _cell(make_dataset, [90.0] * 5)
    result = integrity.run(dataset, {}, window)
    assert result.report.empty
    assert result.band(1, "Charge") == "unknown"
    assert result.termination.empty
    assert not result.not_measurements
