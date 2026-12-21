"""Tests of the dQ/dV signal-processing functions in ``ratatosk.signal``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ratatosk import signal


def _profile_frame(voltages: dict[tuple[int, str], np.ndarray]) -> pd.DataFrame:
    """
    Build a minimal ``Cycle``/``Step``/``Voltage`` frame from per half-cycle voltages.

    Parameters
    ----------
    voltages : dict[tuple[int, str], np.ndarray]
        Voltages keyed by ``(cycle, step)``.

    Returns
    -------
    pd.DataFrame
        One row per voltage.
    """
    frames = [
        pd.DataFrame({"Cycle": cycle, "Step": step, "Voltage": v})
        for (cycle, step), v in voltages.items()
    ]
    return pd.concat(frames, ignore_index=True)


LINEAR = np.linspace(3.0, 4.2, 100)
PLATEAU = np.concatenate(
    [np.linspace(1.0, 1.5, 5), np.full(90, 1.55), np.linspace(1.6, 2.5, 5)]
)
# 80% of points within a 0.2 V band of a 1 V range: IQR/range ~0.13, between the sharp and moderate thresholds.
MODERATE = np.concatenate(
    [np.linspace(3.0, 3.4, 10), np.linspace(3.4, 3.6, 80), np.linspace(3.6, 4.0, 10)]
)


@pytest.mark.parametrize(
    ("voltages", "expected"),
    [
        pytest.param(LINEAR, "broad", id="linear is broad"),
        pytest.param(PLATEAU, "sharp", id="plateau is sharp"),
        pytest.param(MODERATE, "moderate", id="narrow band is moderate"),
    ],
)
def test_classify_dqdv_profile_class(voltages: np.ndarray, expected: str) -> None:
    df = _profile_frame(
        {(c, s): voltages for c in (1, 2, 3) for s in ("Charge", "Discharge")}
    )
    profile = signal.classify_dqdv_profile(df, filename="test")
    assert profile["class"] == expected
    assert set(profile) == {"class", "iqr_fraction", "plateau_fraction", "description"}
    assert 0.0 <= profile["iqr_fraction"] <= 1.0
    assert 0.0 <= profile["plateau_fraction"] <= 1.0


def test_classify_dqdv_profile_values() -> None:
    """A linear sweep has IQR exactly half its range and 1/30th of its points within 20 mV of the median."""
    df = _profile_frame({(2, "Charge"): np.linspace(0.0, 1.0, 1201)})
    profile = signal.classify_dqdv_profile(df)
    assert profile["iqr_fraction"] == pytest.approx(0.5)
    assert profile["plateau_fraction"] == pytest.approx(49 / 1201)


def test_classify_dqdv_profile_skips_first_cycle() -> None:
    """Cycle 1 (formation) is ignored when later cycles exist."""
    df = _profile_frame({(1, "Charge"): PLATEAU, (2, "Charge"): LINEAR})
    assert signal.classify_dqdv_profile(df)["class"] == "broad"


def test_classify_dqdv_profile_single_cycle() -> None:
    """With only one cycle it is used."""
    df = _profile_frame({(1, "Charge"): PLATEAU})
    assert signal.classify_dqdv_profile(df)["class"] == "sharp"


def test_classify_dqdv_profile_missing_columns() -> None:
    profile = signal.classify_dqdv_profile(
        pd.DataFrame({"Voltage": [1.0, 2.0]}), filename="test"
    )
    assert profile["class"] == "broad"
    assert np.isnan(profile["iqr_fraction"])
    assert np.isnan(profile["plateau_fraction"])
    assert profile["description"].startswith("Missing required columns")


@pytest.mark.parametrize(
    "voltages",
    [
        pytest.param(np.linspace(3.0, 4.0, 19), id="too few points"),
        pytest.param(np.linspace(3.0, 3.005, 50), id="range under 10 mV"),
    ],
)
def test_classify_dqdv_profile_nothing_analysable(voltages: np.ndarray) -> None:
    df = _profile_frame({(c, "Charge"): voltages for c in (1, 2)})
    profile = signal.classify_dqdv_profile(df)
    assert profile["class"] == "broad"
    assert np.isnan(profile["iqr_fraction"])
    assert profile["description"].startswith("No analysable half-cycles")


@pytest.mark.parametrize(
    ("profile", "expected"),
    [
        pytest.param({"class": "sharp"}, 1.0, id="sharp dict"),
        pytest.param({"class": "moderate"}, 2.0, id="moderate dict"),
        pytest.param({"class": "broad"}, 5.0, id="broad dict"),
        pytest.param("broad", 5.0, id="broad string"),
        pytest.param("unknown", signal.HISTOGRAM_BIN_MV, id="unknown class"),
        pytest.param({}, signal.HISTOGRAM_BIN_MV, id="no class"),
        pytest.param(None, signal.HISTOGRAM_BIN_MV, id="None"),
    ],
)
def test_histogram_bin_for_profile(
    profile: dict[str, str] | str | None, expected: float
) -> None:
    result = signal.histogram_bin_for_profile(profile)
    assert isinstance(result, float)
    assert result == expected


def test_histogram_bin_for_profile_default() -> None:
    assert signal.histogram_bin_for_profile("unknown", default=7) == 7.0


@pytest.mark.parametrize(
    ("profile", "expected"),
    [
        pytest.param({"class": "sharp"}, 1, id="sharp dict"),
        pytest.param({"class": "moderate"}, 3, id="moderate dict"),
        pytest.param({"class": "broad"}, 16, id="broad dict"),
        pytest.param("sharp", 1, id="sharp string"),
        pytest.param("unknown", signal.HISTOGRAM_SMOOTH_KERNEL, id="unknown class"),
        pytest.param(None, signal.HISTOGRAM_SMOOTH_KERNEL, id="None"),
    ],
)
def test_histogram_smooth_for_profile(
    profile: dict[str, str] | str | None, expected: int
) -> None:
    result = signal.histogram_smooth_for_profile(profile)
    assert isinstance(result, int)
    assert result == expected


def test_histogram_smooth_for_profile_default() -> None:
    assert signal.histogram_smooth_for_profile("unknown", default=4) == 4
