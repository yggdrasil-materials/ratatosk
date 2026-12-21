"""Tests of the dQ/dV signal-processing functions in ``ratatosk.signal``."""

# pylint: disable=protected-access

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.signal import savgol_filter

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


SAVGOL_KEYS = {"smoothing_window", "polyorder", "second_smooth_window"}
SPIKE_KEYS = {"spike_removal", "spike_window_size", "spike_threshold_multiplier"}
PROFILE_KEYS = SAVGOL_KEYS | SPIKE_KEYS | {"rebin_width_mV"}


@pytest.mark.parametrize(
    ("profile_class", "expected"),
    [
        pytest.param(
            "sharp",
            {
                "smoothing_window": 5,
                "spike_removal": False,
                "spike_threshold_multiplier": 10.0,
                "rebin_width_mV": 2.0,
            },
            id="sharp",
        ),
        pytest.param(
            "moderate",
            {
                "smoothing_window": 9,
                "spike_removal": True,
                "spike_threshold_multiplier": 6.0,
                "rebin_width_mV": None,
            },
            id="moderate",
        ),
        pytest.param(
            "broad",
            {
                "smoothing_window": 15,
                "spike_removal": True,
                "spike_threshold_multiplier": 3.0,
                "rebin_width_mV": None,
            },
            id="broad",
        ),
    ],
)
def test_auto_preprocess_params_by_class(
    profile_class: str, expected: dict[str, object]
) -> None:
    profile = {
        "class": profile_class,
        "description": "d",
        "iqr_fraction": 0.1,
        "plateau_fraction": 0.2,
    }
    params = signal.auto_preprocess_params(profile)
    as_dict: dict[str, object] = dict(params)
    assert {k: as_dict[k] for k in expected} == expected
    assert params["polyorder"] == 3
    assert params["histogram_bin_mV"] == signal.histogram_bin_for_profile(profile_class)
    assert params["histogram_smooth_bins"] == signal.histogram_smooth_for_profile(
        profile_class
    )
    assert params["auto_detected"] is True
    assert params["profile_class"] == profile_class
    assert params["profile_description"] == "d"
    assert params["iqr_fraction"] == 0.1
    assert params["plateau_fraction"] == 0.2
    assert set(params) >= PROFILE_KEYS


def test_auto_preprocess_params_missing_profile_fields() -> None:
    """An empty profile is treated as broad, with empty metadata."""
    params = signal.auto_preprocess_params({})
    assert params["profile_class"] == "broad"
    assert params["smoothing_window"] == 15
    assert params["profile_description"] == ""
    assert np.isnan(params["iqr_fraction"])
    assert np.isnan(params["plateau_fraction"])


def test_auto_preprocess_params_user_overrides() -> None:
    """Values other than "auto" override; "auto" and unknown keys do not."""
    params = signal.auto_preprocess_params(
        {"class": "broad"},
        {
            "smoothing_window": 7,
            "spike_removal": "auto",
            "histogram_bin_mV": 99.0,
            "unknown": 1,
        },
    )
    assert params["smoothing_window"] == 7
    assert params["spike_removal"] is True
    assert params["histogram_bin_mV"] == 5.0
    assert "unknown" not in params


def test_remove_spikes_replaces_spike() -> None:
    """A single outlier on a ramp is replaced by the median of its five-point window, [0.4, 0.45, 100, 0.55, 0.6]."""
    series = pd.Series(np.linspace(0.0, 1.0, 21))
    series[10] = 100.0
    despiked, n_spikes = signal.remove_spikes(
        series, window_size=5, threshold_multiplier=3.0
    )
    assert n_spikes == 1
    assert despiked[10] == pytest.approx(0.55)
    assert series[10] == 100.0  # input is not modified
    np.testing.assert_array_equal(despiked.drop(10), series.drop(10))


def test_remove_spikes_clean_series() -> None:
    series = pd.Series(np.linspace(0.0, 1.0, 50))
    despiked, n_spikes = signal.remove_spikes(series)
    assert n_spikes == 0
    pd.testing.assert_series_equal(despiked, series)


def test_remove_spikes_constant_series() -> None:
    """A constant region has zero MAD; the floor stops every point being called a spike."""
    series = pd.Series(np.full(20, 3.0))
    despiked, n_spikes = signal.remove_spikes(series)
    assert n_spikes == 0
    pd.testing.assert_series_equal(despiked, series)


def test_remove_spikes_threshold() -> None:
    """A larger threshold multiplier lets a moderate outlier through."""
    series = pd.Series(np.linspace(0.0, 1.0, 21))
    series[10] = 0.8
    assert signal.remove_spikes(series, threshold_multiplier=3.0)[1] == 1
    assert signal.remove_spikes(series, threshold_multiplier=1000.0)[1] == 0


SMOOTH_VALUES = np.sin(np.linspace(0.0, 2 * np.pi, 50)) + np.tile([0.1, -0.1], 25)


@pytest.mark.parametrize("window_size", [None, 0, 1])
def test_smooth_dqdv_no_window(window_size: int | None) -> None:
    smoothed, was_smoothed = signal.smooth_dqdv(SMOOTH_VALUES, window_size)
    assert not was_smoothed
    np.testing.assert_array_equal(smoothed, SMOOTH_VALUES)
    assert smoothed is not SMOOTH_VALUES


def test_smooth_dqdv_applies_savgol() -> None:
    smoothed, was_smoothed = signal.smooth_dqdv(SMOOTH_VALUES, 7, polyorder=2)
    assert was_smoothed
    np.testing.assert_array_equal(smoothed, savgol_filter(SMOOTH_VALUES, 7, 2))


def test_smooth_dqdv_even_window_made_odd() -> None:
    smoothed, was_smoothed = signal.smooth_dqdv(SMOOTH_VALUES, 6, polyorder=2)
    assert was_smoothed
    np.testing.assert_array_equal(smoothed, savgol_filter(SMOOTH_VALUES, 7, 2))


def test_smooth_dqdv_polyorder_reduced() -> None:
    smoothed, was_smoothed = signal.smooth_dqdv(SMOOTH_VALUES, 5, polyorder=9)
    assert was_smoothed
    np.testing.assert_array_equal(smoothed, savgol_filter(SMOOTH_VALUES, 5, 4))


def test_smooth_dqdv_too_few_points() -> None:
    values = np.arange(5.0)
    smoothed, was_smoothed = signal.smooth_dqdv(values, 5)
    assert not was_smoothed
    np.testing.assert_array_equal(smoothed, values)


def test_smooth_dqdv_filter_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure inside the filter returns the data unsmoothed rather than raising."""

    def _fail(*_args: object) -> np.ndarray:
        msg = "boom"
        raise ValueError(msg)

    monkeypatch.setattr(signal, "savgol_filter", _fail)
    smoothed, was_smoothed = signal.smooth_dqdv(SMOOTH_VALUES, 7)
    assert not was_smoothed
    np.testing.assert_array_equal(smoothed, SMOOTH_VALUES)


@pytest.mark.parametrize(
    ("voltage", "expected"),
    [
        pytest.param([1.0, 2.0, 4.0], [0.5, 1.5, 1.0], id="uneven spacing"),
        pytest.param([4.0, 2.0, 1.0], [1.0, 1.5, 0.5], id="falling voltage"),
        pytest.param([1.0, 1.0, 1.0], [0.0, 0.0, 0.0], id="stationary"),
        pytest.param([3.0], [1.0], id="single record"),
        pytest.param([], [], id="empty"),
    ],
)
def test_record_dv(voltage: list[float], expected: list[float]) -> None:
    np.testing.assert_allclose(signal._record_dv(voltage), expected)


def test_record_dv_spans_sum_to_range() -> None:
    """The spans of a monotonic sweep add up to its total range."""
    voltage = np.sort(np.random.default_rng(0).uniform(3.0, 4.0, 40))
    assert signal._record_dv(voltage).sum() == pytest.approx(voltage[-1] - voltage[0])


EDGES = np.array([0.0, 1.0, 2.0, 3.0])


@pytest.mark.parametrize(
    ("v0", "v1", "dq", "expected"),
    [
        pytest.param([0.2], [0.8], [1.0], [1.0, 0.0, 0.0], id="inside one bin"),
        pytest.param([0.5], [2.5], [2.0], [0.5, 1.0, 0.5], id="spread over three bins"),
        pytest.param(
            [2.5], [0.5], [2.0], [0.5, 1.0, 0.5], id="order of the pair ignored"
        ),
        pytest.param([1.5], [1.5], [3.0], [0.0, 3.0, 0.0], id="stationary increment"),
        pytest.param(
            [0.5, 1.5],
            [1.5, 1.5],
            [1.0, 2.0],
            [0.5, 2.5, 0.0],
            id="moving and stationary",
        ),
    ],
)
def test_charge_in_bins(
    v0: list[float], v1: list[float], dq: list[float], expected: list[float]
) -> None:
    result = signal._charge_in_bins(np.array(v0), np.array(v1), np.array(dq), EDGES)
    np.testing.assert_allclose(result, expected)


def test_charge_in_bins_conserves_charge() -> None:
    """Every increment inside the edges is counted exactly once."""
    rng = np.random.default_rng(1)
    v = np.sort(rng.uniform(0.0, 3.0, 200))
    dq = rng.uniform(0.0, 1.0, 199)
    v[50:60] = v[50]  # a stationary run
    result = signal._charge_in_bins(v[:-1], v[1:], dq, EDGES)
    assert result.sum() == pytest.approx(dq.sum())
