"""Tests of the cycle-integrity functions in ``ratatosk.analyse``."""

# pylint: disable=protected-access

from __future__ import annotations

import numpy as np
import pytest

from ratatosk import analyse, signal


def test_integrity_defaults() -> None:
    record = analyse.Integrity(cycle=1, step="Charge", capacity=100.0, n_records=50)
    assert record.band == "unknown"
    assert record.over_theoretical_fraction == analyse.OVER_THEORETICAL_FRACTION
    assert np.isnan(record.theoretical_mAh_g)
    assert not record.over_theoretical
    assert record.parasitic_fraction == 0.0


@pytest.mark.parametrize(
    ("ratio", "threshold", "expected"),
    [
        pytest.param(1.3, 1.2, True, id="beyond the tolerance"),
        pytest.param(1.1, 1.2, False, id="within the tolerance"),
        pytest.param(1.1, 1.05, True, id="threshold used is the instance's"),
        pytest.param(np.nan, 1.2, False, id="no ratio"),
    ],
)
def test_integrity_over_theoretical(
    ratio: float, threshold: float, expected: bool
) -> None:
    record = analyse.Integrity(
        cycle=1,
        step="Charge",
        capacity=100.0,
        n_records=50,
        capacity_ratio=ratio,
        over_theoretical_fraction=threshold,
    )
    assert record.over_theoretical is expected


@pytest.mark.parametrize(
    ("capacity", "parasitic", "expected"),
    [
        pytest.param(100.0, 5.0, 0.05, id="share of capacity"),
        pytest.param(0.0, 5.0, np.nan, id="no capacity"),
        pytest.param(np.nan, 5.0, np.nan, id="NaN capacity"),
    ],
)
def test_integrity_parasitic_fraction(
    capacity: float, parasitic: float, expected: float
) -> None:
    record = analyse.Integrity(
        cycle=1,
        step="Charge",
        capacity=capacity,
        n_records=50,
        parasitic_charge=parasitic,
    )
    np.testing.assert_equal(record.parasitic_fraction, expected)


WINDOW = (3.05, 3.95)
CURVE_V = np.linspace(3.05, 3.95, 181)
# A peak at 3.5 V standing on a low shelf: the shelf is 1% of the peak's height.
CURVE_Y = 1.0 + 99.0 * np.exp(-0.5 * ((CURVE_V - 3.5) / 0.02) ** 2)


def _reversal(
    v_mid: float, *, charge: float = 1.0, at_full_current: bool = True
) -> signal.Reversal:
    """
    Build a 2 mV reversal centred on a voltage.

    Parameters
    ----------
    v_mid : float
        Voltage at the middle of the reversal.
    charge : float
        Charge passed, in mAh/g.
    at_full_current : bool
        Whether the current was still at full constant current.

    Returns
    -------
    signal.Reversal
        The reversal.
    """
    return signal.Reversal(
        i0=10,
        i1=11,
        charge=charge,
        v_start=v_mid + 0.001,
        v_end=v_mid - 0.001,
        span_mV=2.0,
        seconds=4.0,
        at_full_current=at_full_current,
        n_records=2,
    )


def _signal(
    reversals: list[signal.Reversal],
    *,
    voltage: np.ndarray = CURVE_V,
    dqdv: np.ndarray = CURVE_Y,
    capacity: float = 100.0,
    n_records: int = 200,
) -> signal.HalfCycleSignal:
    """
    Build a charge half-cycle carrying the given reversals.

    Parameters
    ----------
    reversals : list[signal.Reversal]
        The reversals.
    voltage : np.ndarray
        Voltage axis of the curve.
    dqdv : np.ndarray
        The dQ/dV on that axis.
    capacity : float
        Capacity from the counter, in mAh/g.
    n_records : int
        Raw records in the half-cycle.

    Returns
    -------
    signal.HalfCycleSignal
        The signal.
    """
    return signal.HalfCycleSignal(
        cycle=2,
        step="Charge",
        direction=1.0,
        voltage=voltage,
        dqdv=dqdv,
        dqdv_raw=dqdv,
        capacity=capacity,
        n_records_raw=n_records,
        reversals=reversals,
    )


@pytest.mark.parametrize(
    ("reversal", "mechanism"),
    [
        pytest.param(_reversal(3.5), "plateau", id="on the peak"),
        pytest.param(_reversal(3.3), "parasitic", id="on the shelf"),
        pytest.param(_reversal(3.94), "cv_hold", id="at the limit, full current"),
        pytest.param(
            _reversal(3.94, at_full_current=False),
            "cv_hold",
            id="at the limit, tapering",
        ),
        pytest.param(
            _reversal(3.3, at_full_current=False),
            "current_taper",
            id="tapering away from the limit",
        ),
        pytest.param(_reversal(4.5), "cv_hold", id="beyond the window is at the limit"),
    ],
)
def test_classify_reversals(reversal: signal.Reversal, mechanism: str) -> None:
    (event,) = analyse.classify_reversals(_signal([reversal]), window=WINDOW)
    assert event["mechanism"] == mechanism
    assert event["voltage"] == pytest.approx(0.5 * (reversal.v_start + reversal.v_end))
    assert event["charge"] == reversal.charge
    assert {"i0", "i1", "span_mV", "seconds", "n_records", "dqdv_share"} <= set(event)


def test_classify_reversals_share() -> None:
    (peak,) = analyse.classify_reversals(_signal([_reversal(3.5)]), window=WINDOW)
    (shelf,) = analyse.classify_reversals(_signal([_reversal(3.3)]), window=WINDOW)
    assert peak["dqdv_share"] == pytest.approx(1.0)
    assert shelf["dqdv_share"] == pytest.approx(0.01, abs=1e-3)


def test_classify_reversals_outside_window() -> None:
    """A reversal with no curve sample near it, away from the limits, has no evidence either way."""
    sig = _signal([_reversal(3.3)], voltage=CURVE_V[100:], dqdv=CURVE_Y[100:])
    (event,) = analyse.classify_reversals(sig, window=(3.0, 4.0))
    assert event["mechanism"] == "outside_window"
    assert np.isnan(event["dqdv_share"])


def test_classify_reversals_thresholds() -> None:
    """Both reversals sit on the shelf; a lower plateau share and a wider limit reclassify them."""
    sig = _signal([_reversal(3.3), _reversal(3.9)])
    default = analyse.classify_reversals(sig, window=WINDOW)
    assert [e["mechanism"] for e in default] == ["parasitic", "parasitic"]
    events = analyse.classify_reversals(
        sig, window=WINDOW, plateau_fraction=0.001, limit_tol_mV=100.0
    )
    assert [e["mechanism"] for e in events] == ["plateau", "cv_hold"]


@pytest.mark.parametrize(
    "sig",
    [
        pytest.param(_signal([]), id="no reversals"),
        pytest.param(
            _signal([_reversal(3.5)], voltage=np.empty(0), dqdv=np.empty(0)),
            id="no curve",
        ),
        pytest.param(_signal([_reversal(3.5)], dqdv=np.zeros(181)), id="flat curve"),
    ],
)
def test_classify_reversals_none(sig: signal.HalfCycleSignal) -> None:
    assert not analyse.classify_reversals(sig, window=WINDOW)
