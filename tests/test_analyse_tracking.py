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
