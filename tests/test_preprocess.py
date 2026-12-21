"""Tests of the preprocessing stage, ``ratatosk.preprocess``."""

# pylint: disable=protected-access

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from ratatosk import classes, preprocess, signal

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


def test_preprocess_parameters_histogram(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """Derivative overrides are reported as ignored on the histogram path."""
    dataset = _cell(make_dataset, smoothing_window=7)
    params, ignored = preprocess.preprocess_parameters(dataset, {"class": "broad"})
    assert params["dqdv_method"] == "histogram"
    assert params["smoothing_window"] == 7
    assert params["histogram_bin_mV"] == 5.0
    assert ignored == {"smoothing_window": 7}


def test_preprocess_parameters_derivative(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    dataset = _cell(
        make_dataset, smoothing_window=7, dqdv=classes.DqDv(computation="Derivative")
    )
    params, ignored = preprocess.preprocess_parameters(dataset, {"class": "sharp"})
    assert params["dqdv_method"] == "derivative"
    assert params["smoothing_window"] == 7
    assert params["rebin_width_mV"] == 2.0
    assert not ignored


def test_preprocess_parameters_bin_width(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """A dataset-wide bin width beats the profile's."""
    dataset = _cell(make_dataset, dqdv=classes.DqDv(bin_mv=8.0))
    params, _ignored = preprocess.preprocess_parameters(dataset, {"class": "sharp"})
    assert params["histogram_bin_mV"] == 8.0


def test_preprocess_parameters_bad_method(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    dataset = _cell(make_dataset, dqdv=classes.DqDv(computation="fourier"))
    with pytest.raises(ValueError, match=r"dqdv\.computation must be one of"):
        preprocess.preprocess_parameters(dataset, {"class": "broad"})


def test_half_cycle_signals(make_dataset: Callable[..., classes.Dataset]) -> None:
    dataset = _cell(make_dataset)
    params: signal.PreprocessParams = {
        "dqdv_method": "histogram",
        "histogram_bin_mV": 10.0,
    }
    signals = preprocess.half_cycle_signals(dataset, params, (3.05, 3.95))
    assert list(signals) == [
        (1, "Charge"),
        (1, "Discharge"),
        (2, "Charge"),
        (2, "Discharge"),
    ]
    for (cycle, step), sig in signals.items():
        assert (sig.cycle, sig.step) == (cycle, step)
        assert sig.voltage.size > 0


def test_voltage_reconstructions(make_dataset: Callable[..., classes.Dataset]) -> None:
    dataset = _cell(make_dataset)
    params: signal.PreprocessParams = {
        "dqdv_method": "histogram",
        "histogram_bin_mV": 10.0,
    }
    signals = preprocess.half_cycle_signals(dataset, params, (3.05, 3.95))
    signals[(2, "Discharge")] = signal.HalfCycleSignal(
        cycle=2, step="Discharge", direction=-1.0
    )  # no curve
    reconstruction = preprocess.voltage_reconstructions(dataset, signals)
    assert len(reconstruction) == 3
    for record in reconstruction:
        assert {"ape_pct", "rmse_V", "q_reconstructed", "q_measured", "n"} <= set(
            record
        )
        assert record["rmse_V"] < 0.01


def test_run(make_dataset: Callable[..., classes.Dataset]) -> None:
    result = preprocess.run(_cell(make_dataset))
    assert result.profile["class"] == "broad"
    assert result.params["dqdv_method"] == "histogram"
    assert result.window == pytest.approx((3.05, 3.95))
    assert len(result.signals) == 4
    assert len(result.reconstruction) == 4
    assert not result.trims
    assert not result.overrides_ignored


def test_run_terminal_trim(make_dataset: Callable[..., classes.Dataset]) -> None:
    """Only when asked, the cut-off approach is trimmed off the terminating end of each step."""
    trimmed = preprocess.run(
        _cell(
            make_dataset, terminal_trim=classes.TerminalTrim(run=True, fixed_mv=100.0)
        )
    )
    untrimmed = preprocess.run(_cell(make_dataset))
    assert trimmed.trims == {"Charge": (0.0, 0.1), "Discharge": (0.1, 0.0)}
    charge, discharge = (
        trimmed.signals[(1, "Charge")],
        trimmed.signals[(1, "Discharge")],
    )
    assert charge.voltage.max() < untrimmed.signals[(1, "Charge")].voltage.max() - 0.09
    assert (
        discharge.voltage.min()
        > untrimmed.signals[(1, "Discharge")].voltage.min() + 0.09
    )
    assert (
        trimmed.reconstruction == untrimmed.reconstruction
    )  # measured before the trim


def test_run_derivative_reports_orientation(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """On the derivative path a plateau's backward records are re-signed and counted."""
    up = np.linspace(3.0, 4.0, 200)
    up[[50, 52, 54]] = up[[49, 51, 53]] - 1e-4  # voltage steps backwards while charging
    rows = _rows(1, "Charge", up) + _rows(1, "Discharge", np.linspace(4.0, 3.0, 200))
    for i in (50, 52, 54):
        rows[i]["dQ/dV"] = -5000.0
    result = preprocess.run(
        make_dataset(rows, dqdv=classes.DqDv(computation="derivative"))
    )
    assert result.params["dqdv_method"] == "derivative"
    assert result.signals[(1, "Charge")].n_oriented == 3
