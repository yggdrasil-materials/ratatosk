"""Tests of peak tracking, redox pairing, capacity attribution and the coherence audit in ``ratatosk.analyse``."""

# pylint: disable=protected-access,too-many-lines

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ratatosk import analyse, detect


def test_flag_reliable_peaks() -> None:
    """A vanished area, either flank at the bound it was fitted with, or an unknown is not reliable."""
    frame = pd.DataFrame(
        {
            "amplitude_area": [5.0, 0.001, 5.0, 5.0, np.nan, 5.0],
            "sigma": [0.02, 0.02, 0.0299, 0.02, 0.02, 0.02],
            "sigma_r": [0.02, 0.02, 0.02, 0.0299, 0.02, 0.02],
            "sigma_max_fitted": [0.03, 0.03, 0.03, 0.03, 0.03, np.nan],
        }
    )
    assert analyse._flag_reliable_peaks(frame).tolist() == [
        True,
        False,
        False,
        False,
        False,
        True,
    ]
    assert analyse._flag_reliable_peaks(frame, sigma_max_mV=20).tolist()[-1] is False


def test_flag_reliable_peaks_without_columns() -> None:
    """
    Missing columns are not held against a component, and no components give no flags.

    A symmetric peak at its width limit is still unreliable without a right-hand width column.
    """
    assert analyse._flag_reliable_peaks(pd.DataFrame({"sigma": [0.02]})).tolist() == [
        True
    ]
    assert analyse._flag_reliable_peaks(None).empty
    assert analyse._flag_reliable_peaks(pd.DataFrame()).empty
    symmetric = pd.DataFrame({"amplitude_area": [5.0], "sigma": [0.199]})
    assert analyse._flag_reliable_peaks(symmetric).tolist() == [False]


def test_coherent_net_change() -> None:
    """The net change is measured between the medians at either end of the first run of cycles without a gap."""
    cycles = [1, 2, 3, 4, 5, 6, 10, 11]
    values = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 99.0, 99.0]
    net, start, end, first, last, n = analyse._coherent_net_change(cycles, values)
    assert (net, start, end, first, last, n) == (3.0, 11.0, 14.0, 1.0, 6.0, 6)
    assert analyse._coherent_net_change(cycles, values, gap_break=4)[5] == 8
    assert analyse._coherent_net_change(cycles, values, edge_n=1)[0] == 5.0


def test_coherent_net_change_too_few() -> None:
    """Too few finite points give no net change, while still reporting the cycles counted."""
    net, _start, _end, first, last, n = analyse._coherent_net_change(
        [1, 2, 3], [1.0, 2.0, np.nan]
    )
    assert np.isnan(net)
    assert (first, last, n) == (1.0, 2.0, 2)
    assert analyse._coherent_net_change([1], [1.0])[5] == 0


def _history(
    status: list[str],
    centre: list[float] | None = None,
    reliable: list[bool] | None = None,
) -> pd.DataFrame:
    """
    Build one peak's tracking history from cycle 1.

    Parameters
    ----------
    status : list[str]
        The status of each cycle.
    centre : list[float] | None
        The centre of each, in volts; a steady 3.5 V when None.
    reliable : list[bool] | None
        Whether each is reliable; the column is left out when None.

    Returns
    -------
    pd.DataFrame
        The history.
    """
    frame = pd.DataFrame(
        {
            "cycle": range(1, len(status) + 1),
            "status": status,
            "centre": (
                centre
                if centre is not None
                else [3.5 + 0.0001 * k for k in range(len(status))]
            ),
        }
    )
    if reliable is not None:
        frame["reliable"] = reliable
    return frame


def test_discontinuity_events_dropout() -> None:
    """A run of three lost cycles after twenty good ones is an event, and the peak was established."""
    history = _history(["tracked"] * 20 + ["lost"] * 3 + ["tracked"] * 5)
    assert analyse._discontinuity_events(history)[:2] == (1, 21)
    assert analyse._discontinuity_events(history)[3]
    short = _history(["tracked"] * 5 + ["lost"] * 3 + ["tracked"] * 5)
    assert not analyse._discontinuity_events(short)[3]


def test_discontinuity_events_terminal() -> None:
    """A run at the end of the record needs to be longer; the fit limit's trailing rows are not a failure."""
    assert (
        analyse._discontinuity_events(_history(["tracked"] * 20 + ["lost"] * 5))[0] == 0
    )
    assert analyse._discontinuity_events(_history(["tracked"] * 20 + ["lost"] * 10))[
        :2
    ] == (1, 21)
    assert (
        analyse._discontinuity_events(_history(["tracked"] * 20 + ["no_fit"] * 30))[0]
        == 0
    )
    n, first, _step, established = analyse._discontinuity_events(
        _history(["no_fit"] * 5)
    )
    assert (n, established) == (0, True)
    assert np.isnan(first)


def test_discontinuity_events_step() -> None:
    """A centre jump far beyond the usual step between consecutive reliable cycles is an event."""
    centre = [3.5 + 0.001 * k for k in range(10)] + [3.7 + 0.001 * k for k in range(10)]
    n, first, max_step, _ = analyse._discontinuity_events(
        _history(["tracked"] * 20, centre)
    )
    assert (n, first) == (1, 11)
    assert max_step == pytest.approx(191.0)


def test_discontinuity_events_unreliable() -> None:
    """Tracked but not reliable is not good; with fewer than three good cycles there is nothing to judge."""
    history = _history(
        ["tracked"] * 20 + ["tracked"] * 3 + ["tracked"] * 5,
        reliable=[True] * 20 + [False] * 3 + [True] * 5,
    )
    assert analyse._discontinuity_events(history)[:2] == (1, 21)
    assert analyse._discontinuity_events(_history(["tracked"] * 2))[0] == 0


def _ref(voltages: list[float], shoulders: list[bool] | None = None) -> pd.DataFrame:
    """
    Build reference peaks numbered from 1.

    Parameters
    ----------
    voltages : list[float]
        Their voltages.
    shoulders : list[bool] | None
        Which are shoulders; the column is left out when None.

    Returns
    -------
    pd.DataFrame
        The peaks.
    """
    frame = pd.DataFrame({"voltage": voltages, "peak_id": range(1, len(voltages) + 1)})
    if shoulders is not None:
        frame["is_shoulder"] = shoulders
    return frame


def test_auto_pair_peaks_global() -> None:
    """Two close couples pair crosswise-free, by voltage, with the charge peak above the discharge peak."""
    pairs = analyse._auto_pair_peaks(
        _ref([3.95, 3.75]), _ref([3.70, 3.90], [False, True])
    )
    assert [(c, d) for c, d, _cv, _dv, _sh in pairs] == [(2, 1), (1, 2)]
    assert [sh for *_rest, sh in pairs] == [False, True]
    assert pairs[0][2:4] == (3.75, 3.70)


def test_auto_pair_peaks_constraints() -> None:
    """Too far apart, or of the wrong sign, is not a pair; an anode expects the other sign."""
    assert not analyse._auto_pair_peaks(_ref([3.9]), _ref([3.5]))
    assert not analyse._auto_pair_peaks(_ref([3.70]), _ref([3.75]))
    assert analyse._auto_pair_peaks(_ref([3.70]), _ref([3.75]), is_anode=True)[0][
        :2
    ] == (1, 1)
    assert analyse._auto_pair_peaks(_ref([3.9]), _ref([3.5]), max_sep_mV=500)[0][
        :2
    ] == (1, 1)
    assert not analyse._auto_pair_peaks(pd.DataFrame(), _ref([3.5]))


def test_area() -> None:
    """The area is the magnitude of the in-window area, or of the fitted area where that is missing."""
    frame = pd.DataFrame(
        {"area_in_window": [-2.0, np.nan], "amplitude_area": [3.0, 4.0]}
    )
    assert analyse._area(frame).tolist()[0] == 2.0
    assert np.isnan(analyse._area(frame).tolist()[1])
    older = pd.DataFrame({"amplitude_area": [-3.0, "4"]})
    assert analyse._area(older).tolist() == [3.0, 4.0]
    assert analyse._area(frame.assign(area_in_window=np.nan)).tolist() == [3.0, 4.0]


def test_countable_area() -> None:
    """A component flagged as pinned at its width or as empty is not counted; without the flags, all are."""
    frame = pd.DataFrame(
        {
            "band_at_width_bound": [False, True, np.nan],
            "area_empty": [False, False, True],
        }
    )
    assert analyse._countable_area(frame).tolist() == [True, False, False]
    assert analyse._countable_area(pd.DataFrame(index=[0, 1])).tolist() == [True, True]


def test_attribution_basis() -> None:
    """The basis is the countable area at the reference cycle, or the earliest tracked cycle without one."""
    tracked = pd.DataFrame(
        {
            "cycle": [2, 2, 2, 3],
            "area_in_window": [10.0, 5.0, 100.0, 7.0],
            "amplitude_area": [10.0, 5.0, 100.0, 7.0],
            "band_at_width_bound": [False, False, True, False],
        }
    )
    assert analyse._attribution_basis(tracked, 2) == (15.0, 2)
    assert analyse._attribution_basis(tracked, 9) == (15.0, 2)
    area, cycle = analyse._attribution_basis(tracked.iloc[0:0], 2)
    assert np.isnan(area)
    assert cycle is None


def test_anomalous_half_cycles() -> None:
    """Components of ANOMALOUS half-cycles are marked; without a usable integrity table, none are."""
    components = pd.DataFrame(
        {"cycle": [1, 1, 2], "step": ["Charge", "Discharge", "Charge"]}
    )
    integrity = pd.DataFrame(
        {
            "cycle": [1, 1, 2, np.nan],
            "step": ["Charge", "Discharge", "Charge", "Charge"],
            "band": ["ANOMALOUS", "suspect", "ok", "ANOMALOUS"],
        }
    )
    assert analyse._anomalous_half_cycles(components, integrity).tolist() == [
        True,
        False,
        False,
    ]
    for missing in (
        None,
        pd.DataFrame(),
        integrity.drop(columns="band"),
        integrity.assign(band="ok"),
    ):
        assert not analyse._anomalous_half_cycles(components, missing).any()


def test_normal_cdf() -> None:
    """The standard normal distribution at a few known points."""
    assert np.allclose(
        analyse._normal_cdf([0.0, 1.0, -1.0]), [0.5, 0.841344746, 0.158655254]
    )


def _fit(cycle: int, components: list[dict[str, float]]) -> dict[str, object]:
    """
    Build one half-cycle's fit result.

    Parameters
    ----------
    cycle : int
        Its cycle; the step is Charge.
    components : list[dict[str, float]]
        Each component's centre, sigma and area, in seed order.

    Returns
    -------
    dict[str, object]
        The fit result.
    """
    return {
        "key": (cycle, "Charge"),
        "success": True,
        "r_squared": 0.99,
        "v_min": 3.5,
        "v_max": 4.2,
        "sigma_max": 0.1,
        "sigma_min": 0.001,
        "components": [
            {
                "peak_index": i,
                "centre": c["centre"],
                "centre_stderr": 0.001,
                "sigma": c["sigma"],
                "amplitude_area": c["area"],
                "amplitude_stderr": 0.01 * c["area"],
                "area_in_window": c["area"],
                "fwhm": 2.3548 * c["sigma"],
                "band_at_width_bound": False,
                "fraction_at_bound": False,
                "component_kind": "peak",
            }
            for i, c in enumerate(components)
        ],
    }


def test_parameters_frame() -> None:
    """One row per component, joined to the detected peak it was seeded from, with the window and reliability tests."""
    seeds = pd.DataFrame(
        {
            "voltage": [3.70, 4.19],
            "is_shoulder": [False, True],
            "is_truncated": [False, True],
            "is_inferred": [False, False],
        }
    )
    detection = detect.Detection(
        name="cell",
        peaks={(2, "Charge"): seeds, (3, "Charge"): seeds.assign(is_inferred=True)},
    )
    pair = [
        {"centre": 3.7, "sigma": 0.02, "area": 10.0},
        {"centre": 4.2, "sigma": 0.02, "area": 5.0},
    ]
    frame = analyse.parameters_frame(
        [_fit(2, pair), _fit(3, pair), {"components": []}], detection
    )
    assert len(frame) == 4
    assert frame["dataset"].unique().tolist() == ["cell"]
    assert frame["component_index"].tolist() == [1, 2, 1, 2]
    assert frame["fit_truncated"].tolist() == [False, True, False, True]
    assert frame["area_outside_window_frac"].iloc[1] == pytest.approx(0.5)
    assert frame["area_outside_window_frac"].iloc[0] == pytest.approx(0.0)
    assert frame["reliability_reason"].iloc[2] == "not detected in this half-cycle"
    assert not frame["reliable"].iloc[2:].any()
    assert frame["area_determinacy"].iloc[0] == "determined"

    integrity = pd.DataFrame({"cycle": [2], "step": ["Charge"], "band": ["ANOMALOUS"]})
    flagged = analyse.parameters_frame(
        [_fit(2, pair)], detection, name="other", integrity=integrity
    )
    assert flagged["dataset"].unique().tolist() == ["other"]
    assert flagged["half_cycle_anomalous"].all()
    assert (
        flagged["reliability_reason"]
        == "this half-cycle passed more charge than the material can hold"
    ).all()

    assert analyse.parameters_frame([], detection).empty


def _peak(**overrides: object) -> dict[str, object]:
    """
    Build one tracked peak's summary.

    Parameters
    ----------
    **overrides : object
        Fields to change.

    Returns
    -------
    dict[str, object]
        The summary entry.
    """
    entry: dict[str, object] = {
        "step": "Charge",
        "reference_voltage": 3.75,
        "tracked": 9,
        "tracking_rate": 0.9,
        "voltage_drift_mV": 12.0,
        "area_retention_pct": 80.0,
        "is_shoulder": False,
        "is_truncated": False,
        "is_ghost": False,
        "discontinuity_events": 0,
        "discontinuity_is_failure": False,
    }
    entry.update(overrides)
    return entry


def test_tracking_counts() -> None:
    """Discontinuities count as failures or transient losses, leaving out shoulders and ghosts."""
    tracking = analyse.Tracking(
        name="cell",
        summary={
            "a": _peak(discontinuity_events=1, discontinuity_is_failure=True),
            "b": _peak(discontinuity_events=2),
            "c": _peak(
                discontinuity_events=1, discontinuity_is_failure=True, is_shoulder=True
            ),
            "d": _peak(discontinuity_events=1, is_ghost=True),
        },
    )
    assert tracking.cell_discontinuity == 1
    assert tracking.transient_losses == 1
    assert np.isnan(tracking.capacity_retention_pct)


def test_tracking_summary_text() -> None:
    """The summary text gives the reference, the cautions and a line per peak with each of its notes."""
    tracking = analyse.Tracking(
        name="cell",
        reference_cycle=2,
        summary={
            "Charge_peak1": _peak(
                is_shoulder=True,
                drift_exceeds_tolerance=True,
                max_centre_step_mV=40.0,
                area_retention_trustworthy=False,
                area_exceeds_capacity=True,
                area_growth_excess_pct=12.0,
                discontinuity_events=1,
                voltage_drift_mV_per_cycle=0.5,
                voltage_drift_first_cycle=2,
                voltage_drift_last_cycle=10,
            ),
            "Charge_peak2": _peak(
                voltage_drift_mV=np.nan,
                area_retention_pct=np.nan,
                is_ghost=True,
                is_truncated=True,
            ),
        },
        ghost_peaks={("Charge", 2)},
        capacity_retention_pct=90.0,
        integral_fidelity={"Charge": 0.5, "Discharge": 1.5},
    )
    text = tracking.summary_text()
    assert "cycle 2" in text
    assert "ghost peaks" in text
    assert "1 peak(s) jumped" in text
    assert "Charge: the dQ/dV curve accounts for only 50%" in text
    assert "Discharge: the dQ/dV curve carries 150%" in text
    assert "capacity retention 90%" in text
    for note in (
        "shoulder",
        "JUMPED 40 mV",
        "AREA NOT A CAPACITY",
        "AREA > CAPACITY by 12 pts",
        "1 discontinuity",
        "transient",
        "+0.50 mV/cycle over c2-10",
        "truncated",
        "ghost",
    ):
        assert note in text
    assert "—" in text.splitlines()[-1]
    assert "Charge_peak" not in text


def test_claim() -> None:
    """Components are claimed one-to-one by the nearest peak within the window; one too far away is not claimed."""
    centres = np.array([3.70, 3.80, 3.71])
    assert analyse._claim(centres, [(1, 3.705), (2, 3.79)], [0, 1, 2], 0.02) == [
        (1, 0),
        (2, 1),
    ]
    assert analyse._claim(centres, [(1, 3.705)], [1, 2], 0.02) == [(1, 2)]
    assert not analyse._claim(centres, [(1, 3.5)], [0, 1, 2], 0.02)


def _components(centres: dict[int, list[float]]) -> pd.DataFrame:
    """
    Build Charge components per cycle.

    Parameters
    ----------
    centres : dict[int, list[float]]
        Each cycle's fitted centres.

    Returns
    -------
    pd.DataFrame
        The component table.
    """
    rows = [
        {"cycle": c, "step": "Charge", "centre": v}
        for c, vs in centres.items()
        for v in vs
    ]
    return pd.DataFrame(rows)


def test_assign_components_chained() -> None:
    """A drifting peak is followed outward from the reference; a primary is claimed before its shoulder."""
    components = _components({1: [3.68], 2: [3.70], 3: [3.72], 4: [3.74], 5: []})
    refs = [(1, 3.70, False)]
    assigned = analyse._assign_components(
        components,
        refs,
        [1, 2, 3, 4, 5],
        "Charge",
        0.025,
        reference_cycle=2,
        chain=True,
    )
    assert assigned == {(2, 1): 0, (3, 1): 0, (4, 1): 0, (1, 1): 0}
    fixed = analyse._assign_components(
        components, refs, [1, 2, 3, 4], "Charge", 0.025, reference_cycle=2, chain=False
    )
    assert (4, 1) not in fixed

    merged = _components({2: [3.70]})
    both = [(1, 3.70, False), (2, 3.705, True)]
    assert analyse._assign_components(merged, both, [2], "Charge", 0.02) == {(2, 1): 0}


def test_cycle_column() -> None:
    """A column is found by its own name or with a cell prefix, but not when a combined table has it for several cells."""
    single = pd.DataFrame({"Cycle": [1], "Discharge_mAh_g": [150.0], "A_CE_%": [99.0]})
    assert analyse.cycle_column(single, ("Discharge_mAh_g",)) == "Discharge_mAh_g"
    assert analyse.cycle_column(single, iter(["Missing", "CE_%"])) == "A_CE_%"
    combined = pd.DataFrame({"A_CE_%": [99.0], "C_CE_%": [98.0]})
    assert analyse.cycle_column(combined, ("CE_%",)) is None
    assert analyse.cycle_column(single, ("Missing",)) is None
    assert analyse.cycle_column(None, ("CE_%",)) is None
    assert analyse.cycle_column(pd.DataFrame(), ("CE_%",)) is None


def test_capacity_retention_pct() -> None:
    """Median of three at each end, from complete cycles with positive capacity, from the reference on."""
    table = pd.DataFrame(
        {
            "Cycle": [1, 2, 3, 4, 5, 6, 7, 8, np.nan],
            "Discharge_mAh_g": [200.0, 100.0, 102.0, 98.0, 90.0, 80.0, 0.0, 10.0, 50.0],
            "Incomplete": [
                False,
                False,
                False,
                False,
                np.nan,
                False,
                False,
                True,
                False,
            ],
        }
    )
    # complete from cycle 2: 100, 102, 98, 90, 80 (7 has no capacity, 8 is incomplete)
    assert analyse.capacity_retention_pct(table, 2) == pytest.approx(90.0)
    assert analyse.capacity_retention_pct(table) == pytest.approx(90.0 / 102.0 * 100.0)
    assert analyse.capacity_retention_pct(
        table.drop(columns="Incomplete"), 2
    ) == pytest.approx(80.0)
    for unusable in (
        None,
        pd.DataFrame(),
        table.drop(columns="Cycle"),
        table.drop(columns="Discharge_mAh_g"),
        table.iloc[:1],
    ):
        assert np.isnan(analyse.capacity_retention_pct(unusable))


def test_flag_low_fidelity() -> None:
    """Per-step medians against the floor and the ceiling; a single float applies to both steps."""
    tracking = analyse.Tracking(
        name="cell",
        summary={
            "Charge_peak1": _peak(),
            "Discharge_peak1": _peak(step="Discharge"),
            "Rest": _peak(step="Rest"),
        },
    )
    fidelity = {
        (1, "Charge"): 0.5,
        (2, "Charge"): 0.7,
        (3, "Charge"): np.nan,
        (1, "Discharge"): 1.5,
    }
    assert analyse.flag_low_fidelity(tracking, fidelity) == [
        "Charge_peak1",
        "Discharge_peak1",
    ]
    assert tracking.integral_fidelity == {
        "Charge": pytest.approx(0.6),
        "Discharge": 1.5,
    }
    assert "only 60%" in tracking.summary["Charge_peak1"]["area_withheld_reason"]
    assert (
        "more charge than the cell passed"
        in tracking.summary["Discharge_peak1"]["area_withheld_reason"]
    )
    assert tracking.summary["Rest"]["area_retention_trustworthy"]
    assert np.isnan(tracking.summary["Rest"]["integral_fidelity"])

    assert not analyse.flag_low_fidelity(tracking, 0.95)
    assert tracking.summary["Charge_peak1"]["area_withheld_reason"] == ""
    assert analyse.flag_low_fidelity(tracking, 0.95, floor=0.99) == [
        "Charge_peak1",
        "Discharge_peak1",
    ]
    assert not analyse.flag_low_fidelity(tracking, None)
    assert not tracking.integral_fidelity


def test_flag_area_growth() -> None:
    """Peaks whose area grew beyond the cell's capacity retention plus headroom are flagged, never ghosts."""
    tracking = analyse.Tracking(
        name="cell",
        summary={
            "grew": _peak(area_retention_pct=120.0),
            "fine": _peak(area_retention_pct=100.0),
            "ghost": _peak(area_retention_pct=300.0, is_ghost=True),
            "unknown": _peak(area_retention_pct=np.nan),
        },
    )
    assert analyse.flag_area_growth(tracking, 90.0) == ["grew"]
    assert tracking.capacity_retention_pct == 90.0
    assert tracking.summary["grew"]["area_growth_excess_pct"] == pytest.approx(15.0)
    assert tracking.summary["fine"]["area_growth_excess_pct"] == pytest.approx(-5.0)
    assert not tracking.summary["ghost"]["area_exceeds_capacity"]
    assert np.isnan(tracking.summary["unknown"]["area_growth_excess_pct"])
    assert analyse.flag_area_growth(tracking, 90.0, headroom_pct=0.0) == [
        "grew",
        "fine",
    ]
    assert not analyse.flag_area_growth(tracking, np.nan)
    assert not any(
        entry["area_exceeds_capacity"] for entry in tracking.summary.values()
    )


def test_component_kinds() -> None:
    """A peak's fitted shapes are listed, the most common one named, and a mix of shapes reported."""
    tracked = pd.DataFrame({"component_kind": ["peak", "band", "peak", None, ""]})
    assert analyse._component_kinds(tracked) == ["peak", "band", "peak"]
    assert analyse._modal_kind(tracked) == "peak"
    assert analyse._kind_is_mixed(tracked)
    assert not analyse._kind_is_mixed(tracked.iloc[[0, 2]])
    assert analyse._modal_kind(pd.DataFrame({"cycle": [1]})) is None
    assert not analyse._component_kinds(None)


def _tracking_inputs() -> tuple[pd.DataFrame, detect.Detection]:
    """
    Fit eight Charge cycles of a drifting, fading peak and a second peak that vanishes in the last; a ninth is unfitted.

    Returns
    -------
    tuple[pd.DataFrame, detect.Detection]
        The component table and the detection it came from, referenced to cycle 2.
    """
    seeds = pd.DataFrame(
        {
            "voltage": [3.70, 4.00],
            "is_shoulder": [False, False],
            "is_truncated": [False, False],
        }
    )
    reference = seeds.assign(peak_id=[1, 2])
    peaks = {(c, "Charge"): seeds for c in range(1, 10)}
    detection = detect.Detection(
        name="cell",
        peaks=peaks,
        reference_cycle=2,
        reference_peaks={"Charge": reference},
    )
    fits = []
    for cycle in range(1, 9):
        pair = [
            {"centre": 3.70 + 0.005 * (cycle - 2), "sigma": 0.02, "area": 20.0 - cycle}
        ]
        if cycle < 8:
            pair.append({"centre": 4.00, "sigma": 0.02, "area": 5.0})
        fits.append(_fit(cycle, pair))
    return analyse.parameters_frame(fits, detection), detection


def test_track_peaks() -> None:
    """Each reference peak is followed through every cycle, with drift and retention from the reference cycle."""
    components, detection = _tracking_inputs()
    tracking = analyse.track_peaks(components, detection, verbose=False)
    table = tracking.tracked_df
    assert len(table) == 18
    first = table[table["tracked_peak_id"] == 1].set_index("cycle")
    assert first["status"].tolist() == ["tracked"] * 8 + ["no_fit"]
    assert first.loc[3, "voltage_shift"] == pytest.approx(0.005)
    second = table[table["tracked_peak_id"] == 2].set_index("cycle")
    assert second.loc[8, "status"] == "disappeared"
    summary = tracking.summary["Charge_peak1"]
    assert summary["tracked"] == 8
    assert summary["tracking_rate"] == pytest.approx(8 / 9)
    # medians of cycles 2-4 and 6-8
    assert summary["voltage_drift_mV"] == pytest.approx(20.0)
    assert (
        summary["voltage_drift_first_cycle"],
        summary["voltage_drift_last_cycle"],
    ) == (3, 7)
    assert summary["area_retention_pct"] == pytest.approx(13.0 / 17.0 * 100.0)
    assert summary["component_kind"] == "peak"
    assert not summary["component_kind_mixed"]
    assert tracking.summary["Charge_peak2"]["disappeared"] == 1
    assert tracking.reference_cycle == 2
    assert not tracking.ghost_peaks


def test_track_peaks_logged(caplog: pytest.LogCaptureFixture) -> None:
    """Peak tracking logs its summary with the window used."""
    components, detection = _tracking_inputs()
    analyse.track_peaks(components, detection, tolerance_mV=1.0)
    assert "[cell] : peak tracking" in caplog.text
    assert "±1 mV" in caplog.text


def test_track_peaks_nothing_to_track() -> None:
    """Without reference peaks there is nothing to track."""
    components, detection = _tracking_inputs()
    detection.reference_peaks = {}
    tracking = analyse.track_peaks(components, detection, verbose=False)
    assert tracking.tracked_df.empty
    assert not tracking.summary


def test_delta_v_summary_text() -> None:
    """Each couple's separation and polarisation trend are described, with its notes; no couples say so."""
    frame = pd.DataFrame(
        {"pair_label": ["3.75/3.70 V"], "pair_involves_truncated": [True]}
    )
    pairs = analyse.DeltaV(
        name="cell",
        pairs=[(1, 2, 3.75, 3.70, True)],
        df=frame,
        changes={"3.75/3.70 V": (12.0, 50.0, 62.0)},
        windows={"3.75/3.70 V": (2.0, 10.0, 8)},
    )
    text = pairs.summary_text()
    assert "Charge 1 (3.750 V) <-> Discharge 2 (3.700 V)   V(chg)-V(dis) +50 mV" in text
    assert "[incl. shoulder]" in text
    assert (
        "polarisation |dV| 50 -> 62 mV (net +12 mV = +1.500 mV/cyc over n=8) cyc 2-10"
        in text
    )
    assert "[truncated peak — centre unreliable]" in text
    assert "none found" in analyse.DeltaV(name="cell").summary_text()


def _couple(widening: float) -> analyse.Tracking:
    """
    Track one couple whose separation widens steadily, from 50 mV at cycle 1.

    Parameters
    ----------
    widening : float
        mV per cycle.

    Returns
    -------
    analyse.Tracking
        Ten cycles of both peaks, the discharge peak untracked at cycle 5, with the charge peak truncated.
    """
    rows = []
    for cycle in range(1, 11):
        gap = (50.0 + widening * (cycle - 1)) / 1000.0
        rows.append(
            {
                "step": "Charge",
                "tracked_peak_id": 1,
                "cycle": cycle,
                "status": "tracked",
                "centre": 3.75 + gap / 2,
                "centre_stderr": 0.003,
                "is_truncated": True,
            }
        )
        rows.append(
            {
                "step": "Discharge",
                "tracked_peak_id": 1,
                "cycle": cycle,
                "status": "disappeared" if cycle == 5 else "tracked",
                "centre": 3.75 - gap / 2,
                "centre_stderr": 0.004,
                "is_truncated": False,
            }
        )
    reference = {"Charge": _ref([3.775]), "Discharge": _ref([3.725])}
    return analyse.Tracking(
        name="cell", tracked_df=pd.DataFrame(rows), reference_peaks=reference
    )


def test_delta_v() -> None:
    """Both centres per cycle where both were tracked, from the end of formation, and the net widening of |dV|."""
    pairs = analyse.delta_v(_couple(2.0), first_cycle=2, verbose=False)
    assert pairs.pairs == [(1, 1, 3.775, 3.725, False)]
    assert pairs.df["cycle"].tolist() == [2, 3, 4, 6, 7, 8, 9, 10]
    assert pairs.df["delta_v_mV"].iloc[0] == pytest.approx(52.0)
    assert pairs.df["delta_v_stderr_mV"].iloc[0] == pytest.approx(5.0)
    assert pairs.df["pair_involves_truncated"].all()
    label = pairs.df["pair_label"].iloc[0]
    net, start, end = pairs.changes[label]
    assert end - start == pytest.approx(net)
    assert net > 0
    everything = analyse.delta_v(_couple(2.0), exclude_formation=False, verbose=False)
    assert everything.df["cycle"].iloc[0] == 1
    assert analyse.delta_v(_couple(2.0), verbose=False).df["cycle"].iloc[0] == 2


def test_delta_v_anode(caplog: pytest.LogCaptureFixture) -> None:
    """On an anode the couple is paired the other way up and polarisation is still the magnitude."""
    tracking = _couple(2.0)
    tracking.reference_peaks = {"Charge": _ref([3.725]), "Discharge": _ref([3.775])}
    table = tracking.tracked_df
    table["centre"] = 7.5 - table["centre"]  # mirror every centre about 3.75 V
    pairs = analyse.delta_v(tracking, is_anode=True, first_cycle=2)
    assert (pairs.df["delta_v_mV"] < 0).all()
    assert next(iter(pairs.changes.values()))[0] > 0
    assert "[cell] : redox pairs" in caplog.text


def test_delta_v_nothing_tracked() -> None:
    """Couples are still paired when nothing was tracked, but have no history."""
    tracking = _couple(2.0)
    tracking.tracked_df = pd.DataFrame()
    pairs = analyse.delta_v(tracking, verbose=False)
    assert pairs.pairs
    assert pairs.df.empty
    assert not pairs.changes


def _attributable() -> analyse.Tracking:
    """
    Track two Charge peaks over cycles 2-4, the second fading and truncated, with peak 2 untracked at cycle 4.

    Returns
    -------
    analyse.Tracking
        Referenced to cycle 2, whose summed area is 10.
    """
    rows = []
    for cycle, (first, second) in {
        2: (6.0, 4.0),
        3: (6.0, 3.0),
        4: (5.0, None),
    }.items():
        rows.append(
            {
                "step": "Charge",
                "cycle": cycle,
                "tracked_peak_id": 1,
                "status": "tracked",
                "area_in_window": first,
                "amplitude_area": first,
                "is_truncated": False,
            }
        )
        rows.append(
            {
                "step": "Charge",
                "cycle": cycle,
                "tracked_peak_id": 2,
                "status": "tracked" if second else "disappeared",
                "area_in_window": second,
                "amplitude_area": second,
                "is_truncated": True,
            }
        )
    reference = {"Charge": _ref([3.7, 4.0])}
    return analyse.Tracking(
        name="cell",
        tracked_df=pd.DataFrame(rows),
        reference_peaks=reference,
        reference_cycle=2,
    )


def test_capacity_attribution() -> None:
    """Each peak's area over the fixed reference total, withheld where the split or the curve is not a measurement."""
    tracking = _attributable()
    table = analyse.capacity_attribution(tracking, verbose=False)["Charge"]
    assert table["cycle"].tolist() == [2, 3, 4]
    assert table["basis_area"].unique().tolist() == [10.0]
    assert table["retained_fraction"].tolist() == pytest.approx([1.0, 0.9, 0.5])
    assert table["peak2_fraction"].iloc[1] == pytest.approx(0.3)
    assert np.isnan(table["peak2_fraction"].iloc[2])
    assert table["peak1_ref_V"].iloc[0] == 3.7
    assert table["peak2_is_truncated"].iloc[0]
    assert not table["attribution_withheld"].any()
    assert not table["closure_interval_measured"].any()

    split = analyse.capacity_attribution(
        tracking,
        closure_intervals={(3, "Charge"): (0.9, 1.0), (4, "Charge"): (0.5, 1.0)},
        unattributed={(2, "Charge"): 0.5},
        verbose=False,
    )["Charge"]
    assert split["attribution_withheld"].tolist() == [True, False, True]
    assert split["unattributed_withheld"].tolist() == [True, False, False]
    assert split["closure_interval_measured"].tolist() == [False, True, True]
    assert np.isnan(split["peak1_fraction"].iloc[2])

    tracking.integral_fidelity = {"Charge": 0.5}
    curve = analyse.capacity_attribution(tracking, verbose=False)["Charge"]
    assert curve["fidelity_withheld"].all()
    assert curve["retained_fraction"].isna().all()
    assert curve["total_area"].tolist() == [10.0, 9.0, 5.0]


def test_capacity_attribution_logged(caplog: pytest.LogCaptureFixture) -> None:
    """The attribution logs what was withheld and why, and each peak's share of the basis."""
    tracking = _attributable()
    measured = {
        (2, "Charge"): (0.9, 1.0),
        (3, "Charge"): (0.9, 1.0),
        (4, "Charge"): (0.5, 1.0),
    }
    analyse.capacity_attribution(tracking, closure_intervals=measured)
    assert "[cell] : capacity attribution" in caplog.text
    assert "WITHHELD on 1/3 cycles" in caplog.text
    assert "cycle 3: 90% of basis retained" in caplog.text
    assert (
        "peak 2 (4.000 V): 30.0% of basis [truncated — area is a lower bound]"
        in caplog.text
    )
    tracking.integral_fidelity = {"Charge": 0.5}
    analyse.capacity_attribution(tracking)
    assert "accounts for only 50%" in caplog.text


def test_capacity_attribution_nothing_tracked() -> None:
    """Nothing tracked gives no attribution."""
    tracking = _attributable()
    tracking.tracked_df = pd.DataFrame()
    assert not analyse.capacity_attribution(tracking, verbose=False)


def test_assign_to_reference() -> None:
    """Two overlapping references take different components; a component too far away, or without a centre, is not used."""
    rel = pd.DataFrame(
        {"cycle": [1, 1, 1, 2, 2], "centre": [3.700, 3.720, 3.900, 3.705, np.nan]},
        index=[10, 11, 12, 20, 21],
    )
    assert analyse._assign_to_reference(rel, [3.71, 3.73], 0.07) == {
        (1, 0): 10,
        (1, 1): 11,
        (2, 0): 20,
    }
    assert not analyse._assign_to_reference(rel, [3.0], 0.07)
    assert not analyse._assign_to_reference(rel, [], 0.07)
    assert not analyse._assign_to_reference(rel.iloc[0:0], [3.7], 0.07)


def _audited(cycles: int = 12) -> tuple[pd.DataFrame, detect.Detection]:
    """
    Build Charge components of a steady peak and a jumping one, and a third reference peak never fitted.

    Parameters
    ----------
    cycles : int
        How many consecutive cycles, from 1.

    Returns
    -------
    tuple[pd.DataFrame, detect.Detection]
        The component table and the detection holding the references.
    """
    rows = []
    for cycle in range(1, cycles + 1):
        rows.append(
            {
                "cycle": cycle,
                "step": "Charge",
                "centre": 3.70 + 0.001 * cycle,
                "amplitude_area": 5.0,
                "reliable": True,
            }
        )
        rows.append(
            {
                "cycle": cycle,
                "step": "Charge",
                "centre": 4.00 + 0.03 * (cycle % 2),
                "amplitude_area": 5.0 * (1 + 2 * (cycle % 2)),
                "reliable": True,
            }
        )
        rows.append(
            {
                "cycle": cycle,
                "step": "Charge",
                "centre": 3.40,
                "amplitude_area": 5.0,
                "reliable": False,
            }
        )
    reference = pd.DataFrame(
        {"voltage": [3.70, 4.00, 3.40], "is_truncated": [False, True, False]}
    )
    return pd.DataFrame(rows), detect.Detection(
        name="cell", reference_peaks={"Charge": reference}
    )


def test_coherence_audit() -> None:
    """Each peak's drift between consecutive cycles decides whether its trend is coherent, and too few cycles cannot."""
    components, detection = _audited()
    audit = analyse.coherence_audit(components, detection, verbose=False)
    assert audit["verdict"].tolist() == [
        "coherent",
        "NOT trend-worthy",
        "never recovered",
    ]
    assert audit["pairs"].tolist() == [11, 11, 0]
    assert audit["median_drift_mV"].iloc[0] == pytest.approx(1.0)
    assert audit["f_drift_over_20mV"].iloc[1] == 1.0
    assert audit["f_area_over_2x"].iloc[1] == 1.0
    short = analyse.coherence_audit(*_audited(3), verbose=False)
    assert short["verdict"].tolist()[:2] == ["not assessable", "not assessable"]
    single = analyse.coherence_audit(*_audited(1), verbose=False)
    assert single["verdict"].tolist()[0] == "never in consecutive cycles"
    assert analyse.coherence_audit(None, detection).empty


def test_coherence_audit_rate_changes(caplog: pytest.LogCaptureFixture) -> None:
    """Pairs across a rate change, or touching a transition cycle, are dropped and counted."""
    components, detection = _audited()
    protocol = {
        "is_variable": True,
        "blocks": [{"cycles": range(1, 6)}, {"cycles": range(7, 13)}],
        "transition_cycles": [6],
    }
    audit = analyse.coherence_audit(components, detection, rate_protocol=protocol)
    assert audit["pairs"].tolist() == [9, 9, 0]
    assert (
        "[cell] : 4 consecutive-cycle pair(s) crossing a rate change excluded"
        in caplog.text
    )
    assert "Fit coherence (profile broad, 36 components, 24 reliable)" in caplog.text
    assert "TRUNCATED; NOT trend-worthy" in caplog.text
    assert (
        "1 coherent   0 questionable   1 NOT trend-worthy   0 not assessable   (3 peak(s) examined)"
        in caplog.text
    )
