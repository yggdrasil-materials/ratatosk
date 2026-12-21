"""Tests of peak tracking, redox pairing, capacity attribution and the coherence audit in ``ratatosk.analyse``."""

# pylint: disable=protected-access

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ratatosk import analyse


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
    assert analyse._flag_reliable_peaks(pd.DataFrame({"sigma": [0.02]})).tolist() == [
        True
    ]
    assert analyse._flag_reliable_peaks(None).empty
    assert analyse._flag_reliable_peaks(pd.DataFrame()).empty
    symmetric = pd.DataFrame({"amplitude_area": [5.0], "sigma": [0.199]})
    assert analyse._flag_reliable_peaks(symmetric).tolist() == [False]


def test_coherent_net_change() -> None:
    cycles = [1, 2, 3, 4, 5, 6, 10, 11]
    values = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 99.0, 99.0]
    net, start, end, first, last, n = analyse._coherent_net_change(cycles, values)
    assert (net, start, end, first, last, n) == (3.0, 11.0, 14.0, 1.0, 6.0, 6)
    assert analyse._coherent_net_change(cycles, values, gap_break=4)[5] == 8
    assert analyse._coherent_net_change(cycles, values, edge_n=1)[0] == 5.0


def test_coherent_net_change_too_few() -> None:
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
    frame = pd.DataFrame(
        {"area_in_window": [-2.0, np.nan], "amplitude_area": [3.0, 4.0]}
    )
    assert analyse._area(frame).tolist()[0] == 2.0
    assert np.isnan(analyse._area(frame).tolist()[1])
    older = pd.DataFrame({"amplitude_area": [-3.0, "4"]})
    assert analyse._area(older).tolist() == [3.0, 4.0]
    assert analyse._area(frame.assign(area_in_window=np.nan)).tolist() == [3.0, 4.0]


def test_countable_area() -> None:
    frame = pd.DataFrame(
        {
            "band_at_width_bound": [False, True, np.nan],
            "area_empty": [False, False, True],
        }
    )
    assert analyse._countable_area(frame).tolist() == [True, False, False]
    assert analyse._countable_area(pd.DataFrame(index=[0, 1])).tolist() == [True, True]


def test_attribution_basis() -> None:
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
