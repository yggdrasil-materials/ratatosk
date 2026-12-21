"""Tests of peak tracking, redox pairing, capacity attribution and the coherence audit in ``ratatosk.analyse``."""

# pylint: disable=protected-access

from __future__ import annotations

import numpy as np
import pandas as pd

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
