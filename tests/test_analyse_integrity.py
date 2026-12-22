"""Tests of the cycle-integrity functions in ``ratatosk.analyse``."""

# pylint: disable=protected-access,too-many-lines

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from ratatosk import analyse, classes, signal

if TYPE_CHECKING:
    from collections.abc import Callable


def test_integrity_defaults() -> None:
    """A new record is unbanded, has no theoretical capacity to exceed and no parasitic charge."""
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
    """
    A record is over the theoretical capacity only when its ratio exceeds the record's own threshold.

    A missing ratio (no theoretical capacity given) is never over.
    """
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
    """The parasitic fraction is the parasitic charge's share of the capacity, and NaN without a capacity."""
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
    cycle: int = 2,
    step: str = "Charge",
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
    cycle : int
        Cycle number.
    step : str
        Step label.

    Returns
    -------
    signal.HalfCycleSignal
        The signal.
    """
    return signal.HalfCycleSignal(
        cycle=cycle,
        step=step,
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
    """
    Each reversal is classified by where it sits on the curve and whether the current was still at full strength.

    On the peak it is a plateau, on the shelf it is parasitic, at or beyond the voltage limit it is a constant-voltage
    hold, and away from the limit with the current tapering it is the taper. Every event keeps the reversal's own fields
    and gains its mid voltage.
    """
    (event,) = analyse.classify_reversals(_signal([reversal]), window=WINDOW)
    assert event["mechanism"] == mechanism
    assert event["voltage"] == pytest.approx(0.5 * (reversal.v_start + reversal.v_end))
    assert event["charge"] == reversal.charge
    assert {"i0", "i1", "span_mV", "seconds", "n_records", "dqdv_share"} <= set(event)


def test_classify_reversals_share() -> None:
    """The dQ/dV share is the curve's height at the reversal as a fraction of its peak."""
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
    """A half-cycle with no reversals, no curve or a flat curve has nothing to classify."""
    assert not analyse.classify_reversals(sig, window=WINDOW)


@pytest.mark.parametrize(
    ("sig", "band", "reason"),
    [
        pytest.param(
            _signal([], n_records=5),
            "too few records",
            "5 records",
            id="too few records",
        ),
        pytest.param(
            _signal([], voltage=np.empty(0), dqdv=np.empty(0)),
            "too few records",
            "no usable curve",
            id="no curve",
        ),
        pytest.param(_signal([]), "clean", "no charge passed backwards", id="clean"),
        pytest.param(
            _signal([_reversal(3.5, charge=5.0)]),
            "clean",
            "5.0 mAh/g did go backwards",
            id="clean with plateau",
        ),
        pytest.param(
            _signal([_reversal(3.3, charge=1.0)]),
            "suspect",
            "1.00 mAh/g (1.00%)",
            id="suspect",
        ),
        pytest.param(
            _signal([_reversal(3.3, charge=3.0)]),
            "ANOMALOUS",
            "3.0 mAh/g (3.0% of",
            id="anomalous",
        ),
        pytest.param(
            _signal([_reversal(3.3, charge=np.nan)]),
            "unknown",
            "1 of 1 reversal(s)",
            id="no charge figure",
        ),
        pytest.param(
            _signal([], capacity=np.nan),
            "unknown",
            "no counter capacity",
            id="no capacity",
        ),
    ],
)
def test_half_cycle_integrity_bands(
    sig: signal.HalfCycleSignal, band: str, reason: str
) -> None:
    """
    Each half-cycle gets the band its evidence supports, and the reason says why.

    Too few records or no curve cannot be read; charge reversed on a plateau is normal; parasitic charge is suspect, or
    ANOMALOUS above the threshold; without a charge figure or a counter capacity the band is unknown.
    """
    record = analyse.half_cycle_integrity(sig, window=WINDOW)
    assert record.band == band
    assert reason in record.reason
    assert (record.cycle, record.step, record.capacity) == (2, "Charge", sig.capacity)


def test_half_cycle_integrity_charges() -> None:
    """Reversed charge is totalled by mechanism, and only the parasitic charge counts towards the fraction."""
    sig = _signal(
        [
            _reversal(3.5, charge=2.0),
            _reversal(3.94, charge=0.5),
            _reversal(3.3, charge=0.25),
        ]
    )
    record = analyse.half_cycle_integrity(sig, window=WINDOW)
    assert (record.plateau_charge, record.cv_charge, record.parasitic_charge) == (
        2.0,
        0.5,
        0.25,
    )
    assert record.n_reversals == 3
    assert record.parasitic_fraction == pytest.approx(0.0025)


def test_half_cycle_integrity_outside_window_charge() -> None:
    """Charge reversed outside the curve's window is recorded separately and does not condemn the half-cycle."""
    sig = _signal(
        [_reversal(3.3, charge=2.0)], voltage=CURVE_V[100:], dqdv=CURVE_Y[100:]
    )
    record = analyse.half_cycle_integrity(sig, window=(3.0, 4.0))
    assert record.outside_window_charge == 2.0
    assert record.band == "clean"


@pytest.mark.parametrize(
    ("theoretical", "band", "reason"),
    [
        pytest.param(
            50.0,
            "ANOMALOUS",
            "2.0x the theoretical capacity of 50 mAh/g",
            id="over the tolerance",
        ),
        pytest.param(
            90.0,
            "suspect",
            "1.11x the theoretical 90 mAh/g",
            id="over theoretical within tolerance",
        ),
        pytest.param(
            200.0, "clean", "no charge passed backwards", id="within theoretical"
        ),
    ],
)
def test_half_cycle_integrity_theoretical(
    theoretical: float, band: str, reason: str
) -> None:
    """
    Passing more charge than the theoretical capacity is ANOMALOUS beyond the tolerance and suspect within it.

    The ratio to the theoretical capacity is recorded either way.
    """
    record = analyse.half_cycle_integrity(
        _signal([]), window=WINDOW, theoretical_mAh_g=theoretical
    )
    assert record.band == band
    assert reason in record.reason
    assert record.theoretical_mAh_g == theoretical
    assert record.capacity_ratio == pytest.approx(100.0 / theoretical)


def test_half_cycle_integrity_suspect_names_reversed_charge() -> None:
    """A suspect over-theoretical half-cycle also says how much of its charge passed backwards."""
    record = analyse.half_cycle_integrity(
        _signal([_reversal(3.5, charge=5.0)]), window=WINDOW, theoretical_mAh_g=90.0
    )
    assert record.band == "suspect"
    assert "5.0 mAh/g of it passed backwards" in record.reason


@pytest.mark.parametrize("theoretical", [None, 0.0, -5.0, "abc", np.nan])
def test_half_cycle_integrity_unusable_theoretical(
    theoretical: float | str | None,
) -> None:
    """Anything but a positive number disables the over-theoretical test rather than tripping it."""
    record = analyse.half_cycle_integrity(
        _signal([]), window=WINDOW, theoretical_mAh_g=theoretical
    )
    assert np.isnan(record.theoretical_mAh_g)
    assert np.isnan(record.capacity_ratio)
    assert record.band == "clean"


def test_half_cycle_integrity_thresholds() -> None:
    """The anomalous fraction, minimum record count and over-theoretical tolerance can each be set."""
    sig = _signal([_reversal(3.3, charge=1.0)])
    assert (
        analyse.half_cycle_integrity(sig, window=WINDOW, anomalous_fraction=0.005).band
        == "ANOMALOUS"
    )
    assert (
        analyse.half_cycle_integrity(sig, window=WINDOW, min_records=500).band
        == "too few records"
    )
    record = analyse.half_cycle_integrity(
        _signal([]), window=WINDOW, theoretical_mAh_g=90.0, over_theoretical=1.05
    )
    assert record.band == "ANOMALOUS"
    assert record.over_theoretical_fraction == 1.05
    assert record.over_theoretical


def _table(flagged: dict[int, float], n_cycles: int = 100) -> pd.DataFrame:
    """
    Build an integrity table of charge half-cycles, the flagged ones at the given capacity ratios.

    Parameters
    ----------
    flagged : dict[int, float]
        Capacity ratio by cycle for the flagged cycles; a ratio of at most 1 is banded ANOMALOUS instead.
    n_cycles : int
        Cycles in the table.

    Returns
    -------
    pd.DataFrame
        The table, with ``cycle``, ``step``, ``band`` and ``capacity_ratio``.
    """
    rows = []
    for cycle in range(1, n_cycles + 1):
        ratio = flagged.get(cycle, 0.9)
        band = "ANOMALOUS" if cycle in flagged and ratio <= 1.0 else "clean"
        rows.append(
            {"cycle": cycle, "step": "Charge", "band": band, "capacity_ratio": ratio}
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("integrity", "sentence"),
    [
        pytest.param(None, "There is no cycle-integrity table", id="None"),
        pytest.param(pd.DataFrame(), "There is no cycle-integrity table", id="empty"),
        pytest.param(
            pd.DataFrame({"cycle": [1]}), "missing the columns", id="no band column"
        ),
    ],
)
def test_cell_integrity_verdict_unknown(
    integrity: pd.DataFrame | None, sentence: str
) -> None:
    """Without a usable integrity table the cell cannot be judged, and the sentence says why."""
    verdict = analyse.cell_integrity_verdict(integrity)
    assert verdict["verdict"] == "unknown"
    assert sentence in verdict["sentence"]


def test_cell_integrity_verdict_sound() -> None:
    """A cell with no flagged half-cycle is sound."""
    verdict = analyse.cell_integrity_verdict(_table({}))
    assert verdict["verdict"] == "sound"
    assert verdict["n_total"] == 100
    assert verdict["n_flagged"] == 0
    assert verdict["sentence"].startswith("No half-cycle of 100 was flagged")


def test_cell_integrity_verdict_formation() -> None:
    """
    Flags confined to the first cycles are put down to formation.

    The verdict records where they start and end, the gaps between them, and the worst over-theoretical ratio.
    """
    verdict = analyse.cell_integrity_verdict(_table({1: 1.5, 3: 0.9}))
    assert verdict["verdict"] == "formation"
    assert (verdict["first"], verdict["last"], verdict["span"], verdict["gaps"]) == (
        1,
        3,
        2,
        (2,),
    )
    assert (verdict["worst_ratio"], verdict["worst_cycle"]) == (1.5, 1)
    assert verdict["steps"] == ("Charge",)
    assert "up to 1.50x the theoretical capacity (cycle 1)" in verdict["sentence"]


def test_cell_integrity_verdict_recurring() -> None:
    """Flags spread regularly across most of the cell's life are recurring, and the sentence gives their spacing."""
    verdict = analyse.cell_integrity_verdict(_table({10: 0.9, 40: 0.9, 70: 0.9}))
    assert verdict["verdict"] == "recurring"
    assert (
        "every 30 cycles or so, across 60% of the life of the cell"
        in verdict["sentence"]
    )


def test_cell_integrity_verdict_clustered() -> None:
    """Flags close together, with clean cycles after them, are a cluster."""
    verdict = analyse.cell_integrity_verdict(_table({10: 0.9, 12: 0.9, 14: 0.9}))
    assert verdict["verdict"] == "clustered"
    assert "for the remaining 86 cycles" in verdict["sentence"]


def test_cell_integrity_verdict_isolated() -> None:
    """A single flagged half-cycle is isolated, and the sentence names its cycle."""
    verdict = analyse.cell_integrity_verdict(_table({50: 0.9}))
    assert verdict["verdict"] == "isolated"
    assert "at cycle(s) 50" in verdict["sentence"]


def test_cell_integrity_verdict_tolerance_counts() -> None:
    """Over theoretical by less than the tolerance is flagged, counted separately and explained."""
    verdict = analyse.cell_integrity_verdict(_table({50: 1.05, 60: 1.5}))
    assert verdict["n_over_theoretical"] == 2
    assert verdict["n_over_theoretical_escalated"] == 1
    assert verdict["n_over_theoretical_within_tolerance"] == 1
    assert (
        "1 of them is over the theoretical capacity by less than the 20%"
        in verdict["sentence"]
    )


def test_cell_integrity_verdict_reference_and_cycles() -> None:
    """A later reference cycle extends formation; a longer record changes the span test."""
    assert (
        analyse.cell_integrity_verdict(_table({10: 0.9}), reference_cycle=20)["verdict"]
        == "formation"
    )
    table = _table({10: 0.9, 40: 0.9, 70: 0.9})
    assert analyse.cell_integrity_verdict(table, n_cycles=200)["verdict"] == "clustered"


def _capacities(discharge: list[float]) -> dict[tuple[int, str], float]:
    """
    Build per half-cycle capacities from a list of discharge capacities, one per cycle from cycle 1.

    Parameters
    ----------
    discharge : list[float]
        Discharge capacity of each cycle in mAh/g.

    Returns
    -------
    dict[tuple[int, str], float]
        Capacities keyed by ``(cycle, step)``, with a charge of 999 mAh/g each cycle that must be ignored.
    """
    out: dict[tuple[int, str], float] = {}
    for cycle, capacity in enumerate(discharge, 1):
        out[(cycle, "Charge")] = 999.0
        out[(cycle, "Discharge")] = capacity
    return out


def test_last_useful_cycle_dies() -> None:
    """The last useful cycle is the one before the discharge capacity stays below the floor, and the reason says when."""
    last, reason = analyse.last_useful_cycle(_capacities([100.0] * 10 + [1.0] * 5))
    assert last == 10
    assert reason == (
        "discharge capacity fell below 2.00 mAh/g (2% of this cell's working capacity, 100.0) for 3 consecutive "
        "cycles from cycle 11"
    )


def test_last_useful_cycle_never_dies() -> None:
    """A brief dip below the floor, shorter than the run, does not end the cell's useful life."""
    last, reason = analyse.last_useful_cycle(
        _capacities([100.0, 90.0, 80.0, 1.0, 1.0, 70.0])
    )
    assert last is None
    assert reason == "never fell below 1.90 mAh/g for 3 cycles running"


def test_last_useful_cycle_dead_from_the_start() -> None:
    """A cell dead from its first cycle returns that cycle, never None, so one cycle is fitted rather than all."""
    last, _reason = analyse.last_useful_cycle(
        _capacities([0.0, 0.0, 0.0, 0.0, 100.0] + [0.0] * 5)
    )
    assert last == 1


def test_last_useful_cycle_ignores_non_finite() -> None:
    """A missing discharge capacity is skipped rather than read as a dead cycle."""
    capacities = _capacities([100.0] * 10 + [1.0] * 5)
    capacities[(5, "Discharge")] = np.nan
    assert analyse.last_useful_cycle(capacities)[0] == 10


@pytest.mark.parametrize(
    ("discharge", "reason"),
    [
        pytest.param([100.0, 100.0, 100.0], "too few cycles to judge", id="too few"),
        pytest.param([0.0] * 6, "no usable reference capacity", id="never delivered"),
    ],
)
def test_last_useful_cycle_undecided(discharge: list[float], reason: str) -> None:
    """Too few cycles, or no capacity to measure against, leaves the question undecided, and the reason says why."""
    assert analyse.last_useful_cycle(_capacities(discharge)) == (None, reason)


def test_last_useful_cycle_options() -> None:
    """The capacity fraction and run length can each be set."""
    capacities = _capacities([100.0] * 10 + [30.0, 30.0] + [100.0] * 5)
    assert analyse.last_useful_cycle(capacities)[0] is None
    assert analyse.last_useful_cycle(capacities, fraction=0.5, run=2)[0] == 10


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("01:02:03", 3723.0, id="HH:MM:SS"),
        pytest.param("2-01:00:00", 2 * 86400.0 + 3600.0, id="D-HH:MM:SS"),
        pytest.param("05:30", 330.0, id="MM:SS"),
        pytest.param("42.5", 42.5, id="seconds"),
        pytest.param("abc", np.nan, id="unreadable"),
        pytest.param("x-01:00:00", np.nan, id="bad days"),
    ],
)
def test_clock_to_seconds(value: str, expected: float) -> None:
    """Clock times in every format the cyclers write are converted to seconds, and anything else to NaN."""
    np.testing.assert_equal(analyse._clock_to_seconds(value), expected)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        pytest.param([0, 10, 20], [0.0, 10.0, 20.0], id="numeric"),
        pytest.param(["00:00:10", "00:01:00"], [10.0, 60.0], id="timedelta strings"),
        pytest.param(["abc", "def"], [np.nan, np.nan], id="unreadable"),
        pytest.param([], [], id="empty"),
    ],
)
def test_to_seconds(values: list[object], expected: list[float]) -> None:
    """A column of numbers or clock times is converted to float seconds, with unreadable entries as NaN."""
    result = analyse._to_seconds(values)
    assert result.dtype == float
    np.testing.assert_array_equal(result.to_numpy(), expected)


@pytest.mark.xfail(
    strict=True,
    reason="pandas parses '1-00:00:10' as minus 4 days 04:00:10 rather than failing, so the D-HH:MM:SS fallback "
    "is never reached; kept as the 1.9.0.75 notebook behaves, for parity",
)
def test_to_seconds_days() -> None:
    """Clock times with a day count are converted to seconds; this fails, as it does in the notebook."""
    np.testing.assert_array_equal(
        analyse._to_seconds(["1-00:00:10", "1-00:01:00"]).to_numpy(), [86410.0, 86460.0]
    )


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        pytest.param(
            pd.DataFrame({"Time": ["00:00:00", "00:00:30", "00:01:00"]}),
            60.0,
            id="resetting Time",
        ),
        pytest.param(
            pd.DataFrame({"Total Time": [3600.0, 3630.0, 3660.0]}),
            3660.0,
            id="cumulative is the max",
        ),
        pytest.param(
            pd.DataFrame({"Time": [np.nan, np.nan], "Test Time": [10.0, 40.0]}),
            40.0,
            id="falls through",
        ),
        pytest.param(pd.DataFrame({"Time": ["00:00:05"]}), np.nan, id="one reading"),
        pytest.param(
            pd.DataFrame({"Voltage": [3.0, 3.1]}), np.nan, id="no time column"
        ),
    ],
)
def test_half_cycle_seconds(frame: pd.DataFrame, expected: float) -> None:
    """
    A half-cycle's duration is read from the first time column that has one.

    A step time that resets is read from its span, a cumulative time from its maximum; one reading or no time column
    gives NaN.
    """
    np.testing.assert_equal(analyse._half_cycle_seconds(frame), expected)


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        pytest.param(
            pd.DataFrame({"Step end reason": [None, "Time limit "]}),
            "Time limit",
            id="last reason",
        ),
        pytest.param(
            pd.DataFrame({"Stop reason": ["Voltage", "-"]}), "", id="placeholder"
        ),
        pytest.param(pd.DataFrame({"End reason": ["nan"]}), "", id="the text nan"),
        pytest.param(pd.DataFrame({"End reason": [None, None]}), "", id="all missing"),
        pytest.param(pd.DataFrame({"Voltage": [3.0]}), "", id="no reason column"),
    ],
)
def test_step_end_reason(frame: pd.DataFrame, expected: str) -> None:
    """The cycler's reason for ending a step is its last recorded value, and placeholders count as no reason."""
    assert analyse._step_end_reason(frame) == expected


def _cycling_rows(
    n_cycles: int = 4,
    ends: dict[tuple[int, str], float] | None = None,
    records: dict[tuple[int, str], int] | None = None,
) -> list[dict[str, object]]:
    """
    Build the records of a cell cycled between 3.0 and 4.2 V, 20 records 2 s apart per half-cycle.

    Parameters
    ----------
    n_cycles : int
        Number of cycles.
    ends : dict[tuple[int, str], float] | None
        Voltage at which a half-cycle stops instead of its cut-off, keyed by ``(cycle, step)``.
    records : dict[tuple[int, str], int] | None
        Number of records in a half-cycle instead of 20, keyed by ``(cycle, step)``.

    Returns
    -------
    list[dict[str, object]]
        One dict per record, in acquisition order.
    """
    ends, records = ends or {}, records or {}
    rows: list[dict[str, object]] = []
    for cycle in range(1, n_cycles + 1):
        for step, (start, stop) in (("Charge", (3.0, 4.2)), ("Discharge", (4.2, 3.0))):
            n = records.get((cycle, step), 20)
            voltage = np.linspace(start, ends.get((cycle, step), stop), n)
            sign = 1.0 if step == "Charge" else -1.0
            for i, v in enumerate(voltage):
                rows.append(
                    {
                        "Cycle": cycle,
                        "Step": step,
                        "Voltage": float(v),
                        "Charge_Capacity": float(i) if step == "Charge" else 0.0,
                        "Discharge_Capacity": float(i) if step == "Discharge" else 0.0,
                        "dQ/dV": 10.0 * sign,
                        "Current(A)": 0.001 * sign,
                        "Time": f"00:00:{2 * i:02d}",
                    }
                )
    return rows


def test_termination_check_all_reached(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """
    Every half-cycle of a cell that always reaches its cut-off is marked as reaching it.

    The cut-off is measured from the half-cycle's peers in the same direction, and only the last half-cycle is marked
    as the last.
    """
    table = analyse.termination_check(make_dataset(_cycling_rows()))
    assert list(table.columns) == [
        "cycle",
        "step",
        "direction",
        "v_end",
        "duration_s",
        "end_reason",
        "is_last",
        "v_limit",
        "short_mV",
        "duration_frac",
        "reached",
        "termination_class",
    ]
    assert len(table) == 8
    assert table["reached"].all()
    assert (table["termination_class"] == "reached the cut-off").all()
    assert table["is_last"].tolist() == [False] * 7 + [True]
    np.testing.assert_allclose(
        table["v_limit"], np.where(table["direction"] > 0, 4.2, 3.0)
    )
    np.testing.assert_allclose(table["short_mV"], 0.0, atol=1e-9)
    np.testing.assert_allclose(table["duration_s"], 38.0)
    np.testing.assert_allclose(table["duration_frac"], 1.0)


def test_termination_check_still_running(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """The last half-cycle, short of its cut-off after a short time, was caught by the export."""
    rows = _cycling_rows(ends={(4, "Discharge"): 3.6}, records={(4, "Discharge"): 10})
    table = analyse.termination_check(make_dataset(rows))
    last = table.iloc[-1]
    assert not last["reached"]
    assert last["short_mV"] == pytest.approx(600.0)
    assert last["duration_frac"] == pytest.approx(18.0 / 38.0)
    assert last["termination_class"] == "still running when exported"


def test_termination_check_terminated_early(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """A half-cycle that ran a normal length of time and stopped short stopped on something else."""
    table = analyse.termination_check(
        make_dataset(_cycling_rows(ends={(2, "Charge"): 4.0}))
    )
    row = table[(table["cycle"] == 2) & (table["step"] == "Charge")].iloc[0]
    assert not row["reached"]
    assert row["short_mV"] == pytest.approx(200.0)
    assert row["termination_class"] == "terminated early, not on voltage"


def test_termination_check_end_reason(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """A half-cycle that stopped short is classed by the cycler's own reason when it recorded one."""
    rows = _cycling_rows(ends={(2, "Charge"): 4.0})
    for row in rows:
        row["Step end reason"] = (
            "Time limit" if (row["Cycle"], row["Step"]) == (2, "Charge") else None
        )
    table = analyse.termination_check(make_dataset(rows))
    assert "ended on: Time limit" in table["termination_class"].tolist()


def test_termination_check_tolerance(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """A shortfall within the tolerance counts as reaching the cut-off."""
    rows = _cycling_rows(ends={(2, "Charge"): 4.17})
    assert not analyse.termination_check(make_dataset(rows))["reached"].all()
    assert analyse.termination_check(make_dataset(rows), tol_mv=50.0)["reached"].all()


def test_termination_check_too_few_peers(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """With fewer than two peers going the same way there is no reference, and nothing is judged."""
    table = analyse.termination_check(make_dataset(_cycling_rows(n_cycles=2)))
    assert table["v_limit"].isna().all()
    assert table["reached"].all()


def test_half_cycles_in_progress_caught(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """The last half-cycle, short of its cut-off after a short time, was caught by the export, and the reason says so."""
    dataset = make_dataset(
        _cycling_rows(ends={(4, "Discharge"): 3.6}, records={(4, "Discharge"): 10})
    )
    keys, reason = analyse.half_cycles_in_progress(dataset)
    assert keys == {(4, "Discharge")}
    assert reason.startswith(
        "cycle 4 Discharge ended at 3.6000 V, 600 mV short of the 3.0000 V cut-off"
    )
    assert "after 47% of a normal half-cycle's duration" in reason


def test_half_cycles_in_progress_finished(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """When every half-cycle reached its cut-off, nothing was caught mid-flight."""
    keys, reason = analyse.half_cycles_in_progress(make_dataset(_cycling_rows()))
    assert keys == set()
    assert reason.endswith("so nothing was caught mid-flight")


def test_half_cycles_in_progress_stopped_not_caught(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """The last half-cycle stopped short after a normal duration: a fault, not a snapshot."""
    keys, reason = analyse.half_cycles_in_progress(
        make_dataset(_cycling_rows(ends={(4, "Discharge"): 3.6}))
    )
    assert keys == set()
    assert (
        "terminated early, not on voltage. It is treated as a finished half-cycle"
        in reason
    )


def test_half_cycles_in_progress_no_reference(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """Without enough half-cycles to establish the cut-off, none can be called caught."""
    rows = _cycling_rows(
        n_cycles=2, ends={(2, "Discharge"): 3.6}, records={(2, "Discharge"): 10}
    )
    checked = analyse.termination_check(make_dataset(rows))
    checked.loc[checked.index[-1], "reached"] = False
    assert analyse.half_cycles_in_progress(make_dataset(rows), checked=checked) == (
        set(),
        "too few half-cycles to establish the cut-off voltage",
    )


def test_half_cycles_in_progress_empty(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """With no half-cycles there is nothing to judge."""
    dataset = make_dataset(_cycling_rows())
    assert analyse.half_cycles_in_progress(dataset, checked=pd.DataFrame()) == (
        set(),
        "no half-cycles to judge",
    )


def test_early_terminations(make_dataset: Callable[..., classes.Dataset]) -> None:
    """Only half-cycles that stopped short without being caught by the export are reported."""
    rows = _cycling_rows(
        ends={(2, "Charge"): 4.0, (4, "Discharge"): 3.6}, records={(4, "Discharge"): 10}
    )
    early = analyse.early_terminations(make_dataset(rows))
    assert list(early.columns) == list(analyse.EARLY_TERMINATION_COLUMNS)
    assert early[["cycle", "step"]].to_numpy().tolist() == [[2, "Charge"]]


def test_early_terminations_none(make_dataset: Callable[..., classes.Dataset]) -> None:
    """A cell that always reached its cut-off, or an empty termination check, has no early terminations."""
    dataset = make_dataset(_cycling_rows())
    assert analyse.early_terminations(dataset).empty
    assert analyse.early_terminations(dataset, checked=pd.DataFrame()).empty


def _signals() -> dict[tuple[int, str], signal.HalfCycleSignal]:
    """
    Build four half-cycles: clean, anomalous, too short to read, and over the theoretical capacity of 150 mAh/g.

    Returns
    -------
    dict[tuple[int, str], signal.HalfCycleSignal]
        The signals keyed by ``(cycle, step)``, deliberately out of order.
    """
    return {
        (2, "Discharge"): _signal(
            [_reversal(3.3, charge=3.0)], cycle=2, step="Discharge"
        ),
        (1, "Charge"): _signal([_reversal(3.94, charge=0.5)], cycle=1),
        (1, "Discharge"): _signal([], n_records=5, cycle=1, step="Discharge"),
        (2, "Charge"): _signal([_reversal(3.5, charge=2.0)], capacity=200.0),
    }


def test_integrity_report(caplog: pytest.LogCaptureFixture) -> None:
    """
    The report has one row per half-cycle, in cycle order, with its band, and logs a summary.

    The band lookup it returns answers for every half-cycle and is unknown for any other. The log counts each band,
    totals the unaccounted charge, and reports the half-cycles over the theoretical capacity and the constant-voltage
    holds.
    """
    report, band = analyse.integrity_report(
        _signals(), window=WINDOW, filename="cell", theoretical_mAh_g=150.0
    )
    assert list(report.columns) == [
        "dataset",
        "cycle",
        "step",
        "capacity",
        "theoretical_mAh_g",
        "capacity_ratio",
        "over_theoretical",
        "n_records",
        "n_reversals",
        "plateau_charge",
        "cv_charge",
        "parasitic_charge",
        "parasitic_fraction",
        "band",
        "reason",
    ]
    assert report[["cycle", "step"]].to_numpy().tolist() == [
        [1, "Charge"],
        [1, "Discharge"],
        [2, "Charge"],
        [2, "Discharge"],
    ]
    assert report["band"].tolist() == [
        "clean",
        "too few records",
        "ANOMALOUS",
        "ANOMALOUS",
    ]
    assert (report["dataset"] == "cell").all()
    assert report["over_theoretical"].tolist() == [False, False, True, False]
    assert band(2, "Charge") == "ANOMALOUS"
    assert band(1, "Discharge") == "too few records"
    assert band(9, "Charge") == "unknown"
    text = caplog.text
    assert "[cell] : Half-cycles 4, 1 clean, 2 ANOMALOUS, 1 too few records" in text
    assert "3 mAh/g unaccounted for across 2 half-cycle(s)" in text
    assert "1 half-cycle(s) passed more charge than the material can hold." in text
    assert "up to 1.3x theoretical" in text
    assert "Constant-voltage hold 1 half-cycle(s) median 0.5 mAh/g" in text


def test_integrity_report_plateau_log(caplog: pytest.LogCaptureFixture) -> None:
    """Reversals on a plateau are logged with their median charge."""
    analyse.integrity_report(
        {(1, "Charge"): _signal([_reversal(3.5, charge=2.0)])},
        window=WINDOW,
        filename="cell",
    )
    assert "Plateau reversals 1 of 1 median 2.0 mAh/g" in caplog.text


def test_integrity_report_options(caplog: pytest.LogCaptureFixture) -> None:
    """Every threshold reaches half_cycle_integrity, and verbose=False logs nothing."""
    report, _band = analyse.integrity_report(
        {(1, "Charge"): _signal([_reversal(3.3, charge=1.0)])},
        window=WINDOW,
        verbose=False,
        plateau_fraction=0.001,
        limit_tol_mV=10.0,
        anomalous_fraction=0.001,
        min_records=10,
        over_theoretical=2.0,
    )
    assert report["band"].tolist() == ["clean"]
    assert report["plateau_charge"].tolist() == [1.0]
    assert not caplog.text


def test_integrity_report_empty() -> None:
    """No signals give an empty report, and every half-cycle's band is unknown."""
    report, band = analyse.integrity_report({}, window=WINDOW)
    assert report.empty
    assert band(1, "Charge") == "unknown"
