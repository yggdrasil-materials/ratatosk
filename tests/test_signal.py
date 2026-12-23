"""Tests of the dQ/dV signal-processing functions in ``ratatosk.signal``."""

# pylint: disable=protected-access,too-many-lines

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from scipy.signal import savgol_filter

from ratatosk import classes, signal

if TYPE_CHECKING:
    from collections.abc import Callable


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
    """
    The spread of voltage within a half-cycle decides whether its profile is sharp, moderate or broad.

    A plateau holds most records near one voltage (sharp), while a steady slope spreads them across the window
    (broad).
    """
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
    """
    A dataset without the required columns is called broad, and the description says why.

    The fractions are NaN so that the fallback cannot be mistaken for a measured result.
    """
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
    """Half-cycles too short or too narrow in voltage to judge fall back to broad, and the description says why."""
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
    """
    Sharper profiles get narrower bins, so that narrow peaks are not averaged away.

    The profile may be given as the full dictionary or just its class; anything unrecognised gets the standard
    width.
    """
    result = signal.histogram_bin_for_profile(profile)
    assert isinstance(result, float)
    assert result == expected


def test_histogram_bin_for_profile_default() -> None:
    """A caller can supply its own bin width for an unknown class, and an integer is converted to a float."""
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
    """
    Sharper profiles get less smoothing, so that narrow peaks are not flattened.

    The profile may be given as the full dictionary or just its class; anything unrecognised gets the standard
    kernel.
    """
    result = signal.histogram_smooth_for_profile(profile)
    assert isinstance(result, int)
    assert result == expected


def test_histogram_smooth_for_profile_default() -> None:
    """A caller can supply its own smoothing half-width for an unknown class."""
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
    """
    Each profile class gets its own smoothing, despiking and rebinning settings.

    The histogram settings must agree with the individual lookup functions, and the profile that led to the choice
    is recorded alongside the parameters.
    """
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
    """Data without spikes pass through despiking unaltered, so genuine values are never replaced."""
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
    """
    Smoothing can be switched off with a window of None, 0 or 1.

    The result is still a copy, so changing it later cannot alter the caller's data.
    """
    smoothed, was_smoothed = signal.smooth_dqdv(SMOOTH_VALUES, window_size)
    assert not was_smoothed
    np.testing.assert_array_equal(smoothed, SMOOTH_VALUES)
    assert smoothed is not SMOOTH_VALUES


def test_smooth_dqdv_applies_savgol() -> None:
    """Smoothing gives exactly what SciPy's Savitzky-Golay filter gives for the same window and polynomial order."""
    smoothed, was_smoothed = signal.smooth_dqdv(SMOOTH_VALUES, 7, polyorder=2)
    assert was_smoothed
    np.testing.assert_array_equal(smoothed, savgol_filter(SMOOTH_VALUES, 7, 2))


def test_smooth_dqdv_even_window_made_odd() -> None:
    """An even window is widened by one, because the filter needs a central point."""
    smoothed, was_smoothed = signal.smooth_dqdv(SMOOTH_VALUES, 6, polyorder=2)
    assert was_smoothed
    np.testing.assert_array_equal(smoothed, savgol_filter(SMOOTH_VALUES, 7, 2))


def test_smooth_dqdv_polyorder_reduced() -> None:
    """A polynomial order too high for the window is lowered to one the filter accepts, rather than failing."""
    smoothed, was_smoothed = signal.smooth_dqdv(SMOOTH_VALUES, 5, polyorder=9)
    assert was_smoothed
    np.testing.assert_array_equal(smoothed, savgol_filter(SMOOTH_VALUES, 5, 4))


def test_smooth_dqdv_too_few_points() -> None:
    """A curve no longer than the window is returned unsmoothed, and reported as such."""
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
    """
    Each record is credited with half the voltage gap to each of its neighbours.

    The end records have only one neighbour, and falling voltages still give positive spans. A lone record has no
    gap to measure so it is given a weight of one.
    """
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
    """
    Each increment's charge is shared between bins in proportion to how much of its voltage span lies in each.

    An increment that does not move in voltage puts all of its charge in one bin. No charge is lost in any case.
    """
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


# A linear charge: 1 mAh/g per 10 mV from 3.0 to 4.0 V, 101 records, so dQ/dV is 100 mAh/g/V throughout.
HIST_V = np.linspace(3.0, 4.0, 101)
HIST_Q = np.linspace(0.0, 100.0, 101)


def test_histogram_dqdv_linear_charge() -> None:
    """
    Charge passed at a constant rate per volt gives a flat curve at exactly that rate.

    The answer is known in advance here (100 mAh/g over 1 V), so the diagnostics can be checked against it too.
    """
    centres, dqdv, info = signal.histogram_dqdv(
        HIST_V, HIST_Q, bin_width_mV=20.0, window=(2.9, 4.1), smooth_kernel=0
    )
    assert centres.size == dqdv.size == info["n_bins"] == 50
    np.testing.assert_allclose(dqdv, 100.0)
    np.testing.assert_allclose(np.diff(centres), 0.02)
    assert info["bin_width_mV"] == 20.0
    assert not info["widened"]
    assert info["n_empty"] == 0
    assert info["charge_total"] == pytest.approx(100.0)
    assert info["charge_in_window"] == pytest.approx(100.0)
    assert info["dq_per_record"] == pytest.approx(1.0)
    assert info["occupancy"].sum() == 100
    assert info["occupancy_median"] == 2.0


def test_histogram_dqdv_conserves_charge() -> None:
    """Unsmoothed, with a window enclosing the records, the curve integrates back to the charge exactly."""
    rng = np.random.default_rng(2)
    voltage = np.sort(rng.uniform(3.0, 4.0, 300))
    capacity = np.cumsum(rng.uniform(0.0, 1.0, 300))
    _centres, dqdv, info = signal.histogram_dqdv(
        voltage, capacity, bin_width_mV=7.0, window=(2.9, 4.1), smooth_kernel=0
    )
    assert dqdv.sum() * info["bin_width_mV"] / 1000.0 == pytest.approx(
        info["charge_in_window"]
    )


def test_histogram_dqdv_smoothing_conserves_interior_area() -> None:
    """The binomial kernel sums to one, so smoothing moves charge between bins without creating any."""
    capacity = HIST_Q.copy()
    capacity[50:] += 30.0  # a step of 30 mAh/g at 3.5 V
    _c, raw, _i = signal.histogram_dqdv(
        HIST_V, capacity, bin_width_mV=20.0, smooth_kernel=0
    )
    _c, smooth, _i = signal.histogram_dqdv(
        HIST_V, capacity, bin_width_mV=20.0, smooth_kernel=2
    )
    assert smooth.max() < raw.max()
    assert smooth[10:40].sum() == pytest.approx(raw[10:40].sum())


def test_histogram_dqdv_sign() -> None:
    """The sign flips the curve so that discharges plot below zero, without changing its shape."""
    _c, positive, _i = signal.histogram_dqdv(HIST_V, HIST_Q, bin_width_mV=20.0)
    _c, negative, _i = signal.histogram_dqdv(
        HIST_V, HIST_Q, bin_width_mV=20.0, sign=-1.0
    )
    np.testing.assert_array_equal(negative, -positive)


def test_histogram_dqdv_falling_voltage() -> None:
    """A discharge (falling voltage, rising capacity) gives the same magnitude."""
    _c, rising, _i = signal.histogram_dqdv(HIST_V, HIST_Q, bin_width_mV=20.0)
    _c, falling, _i = signal.histogram_dqdv(HIST_V[::-1], HIST_Q, bin_width_mV=20.0)
    np.testing.assert_allclose(falling, rising)


def test_histogram_dqdv_widened_by_record_spacing() -> None:
    """A 1 mV bin across records 10 mV apart is widened to the record spacing."""
    _c, _y, info = signal.histogram_dqdv(
        HIST_V, HIST_Q, bin_width_mV=1.0, smooth_kernel=0
    )
    assert info["widened"]
    assert info["widened_by"] == "record spacing"
    assert info["bin_width_mV"] == pytest.approx(10.0)


def test_histogram_dqdv_widened_by_occupancy() -> None:
    """Records crowded into 10 mV but spread over 1 V are widened to one record per bin on average."""
    voltage = np.concatenate([np.linspace(3.0, 3.01, 80), np.linspace(3.05, 4.0, 20)])
    capacity = np.linspace(0.0, 100.0, 100)
    _c, _y, info = signal.histogram_dqdv(
        voltage, capacity, bin_width_mV=0.1, smooth_kernel=0
    )
    assert info["widened"]
    assert info["widened_by"] == "occupancy"


def test_histogram_dqdv_window() -> None:
    """
    Only charge passed inside the voltage window contributes to the curve.

    The total is still reported in full, so the charge left out by the window can be calculated.
    """
    centres, _y, info = signal.histogram_dqdv(
        HIST_V, HIST_Q, bin_width_mV=20.0, window=(3.2, 3.6), smooth_kernel=0
    )
    assert centres.min() > 3.2
    assert centres.max() < 3.6
    assert info["charge_in_window"] == pytest.approx(40.0)
    assert info["charge_total"] == pytest.approx(100.0)


def test_histogram_dqdv_unvisited_span() -> None:
    """Bins are built only over the span the half-cycle visited; the rest of the window is reported."""
    centres, _y, info = signal.histogram_dqdv(
        HIST_V, HIST_Q, bin_width_mV=20.0, window=(2.5, 4.0), smooth_kernel=0
    )
    assert centres.min() > 3.0
    assert info["unvisited_mV"] == pytest.approx(500.0)


def test_histogram_dqdv_phase_shifts_grid() -> None:
    """
    The bin edges can be moved by a fraction of a bin without changing the bin width.

    This is what allows a later check that a peak belongs to the cell and not to where the edges happened to fall.
    """
    centres, _y, _i = signal.histogram_dqdv(
        HIST_V, HIST_Q, bin_width_mV=20.0, smooth_kernel=0
    )
    shifted, _y, _i = signal.histogram_dqdv(
        HIST_V, HIST_Q, bin_width_mV=20.0, smooth_kernel=0, phase=0.25
    )
    assert shifted[0] == pytest.approx(centres[0] - 0.005)


def test_histogram_dqdv_kernel_trimmed_to_short_curve() -> None:
    """A kernel wider than the curve is trimmed, so voltages and dQ/dV stay the same length."""
    centres, dqdv, _i = signal.histogram_dqdv(
        HIST_V[:7], HIST_Q[:7], bin_width_mV=10.0, smooth_kernel=16
    )
    assert centres.size == dqdv.size


def test_histogram_dqdv_drops_non_finite() -> None:
    """A few NaN or infinite readings do not spread into the finished curve."""
    voltage, capacity = HIST_V.copy(), HIST_Q.copy()
    voltage[5] = np.nan
    capacity[6] = np.inf
    centres, dqdv, _i = signal.histogram_dqdv(voltage, capacity, bin_width_mV=20.0)
    assert centres.size == dqdv.size > 0
    assert np.isfinite(dqdv).all()


@pytest.mark.parametrize(
    ("voltage", "capacity", "window"),
    [
        pytest.param(HIST_V[:4], HIST_Q[:4], None, id="fewer than five records"),
        pytest.param(HIST_V, np.zeros_like(HIST_Q), None, id="no charge passed"),
        pytest.param(HIST_V, HIST_Q, (5.0, 6.0), id="window misses the data"),
        pytest.param(HIST_V, HIST_Q, (3.5, 3.5), id="empty window"),
    ],
)
def test_histogram_dqdv_no_curve(
    voltage: np.ndarray, capacity: np.ndarray, window: tuple[float, float] | None
) -> None:
    """Data that cannot give a curve return empty arrays and a bin count of zero, rather than failing."""
    centres, dqdv, info = signal.histogram_dqdv(voltage, capacity, window=window)
    assert centres.size == dqdv.size == 0
    assert info["n_bins"] == 0


def test_histogram_dqdv_reads_constants_at_call_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Changing the module's default bin width or kernel affects later calls.

    Defaults written into the function signature would be fixed at import and silently ignore the change.
    """
    monkeypatch.setattr(signal, "HISTOGRAM_BIN_MV", 25.0)
    monkeypatch.setattr(signal, "HISTOGRAM_SMOOTH_KERNEL", 0)
    _c, dqdv, info = signal.histogram_dqdv(HIST_V, HIST_Q)
    assert info["bin_width_mV"] == 25.0
    np.testing.assert_allclose(dqdv[1:-1], 100.0)


def test_histogram_dqdv_counting_assignment(monkeypatch: pytest.MonkeyPatch) -> None:
    """With exact charge assignment off, each increment goes wholly into the bin of its midpoint."""
    monkeypatch.setattr(signal, "HISTOGRAM_EXACT_CHARGE", False)
    _c, dqdv, info = signal.histogram_dqdv(
        HIST_V, HIST_Q, bin_width_mV=20.0, smooth_kernel=0
    )
    assert dqdv.sum() * 0.02 == pytest.approx(info["charge_in_window"], rel=0.02)


@pytest.mark.parametrize(
    ("half_width", "expected"),
    [
        pytest.param(0, [1.0], id="identity"),
        pytest.param(1, [0.25, 0.5, 0.25], id="three taps"),
        pytest.param(2, [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16], id="five taps"),
    ],
)
def test_binomial_kernel(half_width: int, expected: list[float]) -> None:
    """The kernel weights are the binomial coefficients, and a half-width of zero does no smoothing."""
    np.testing.assert_allclose(signal.binomial_kernel(half_width), expected)


@pytest.mark.parametrize("half_width", [3, 8, 16])
def test_binomial_kernel_normalised_and_symmetric(half_width: int) -> None:
    """The weights sum to one, so smoothing conserves charge, and are symmetric, so it does not shift peaks."""
    kernel = signal.binomial_kernel(half_width)
    assert kernel.size == 2 * half_width + 1
    assert kernel.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(kernel, kernel[::-1])


RIPPLE_V = np.linspace(3.0, 4.0, 101)
RIPPLE_Y = np.full(101, 100.0)


@pytest.mark.parametrize(
    ("dq_per_record", "bin_width_v"),
    [
        pytest.param(np.nan, 0.01, id="dq per record NaN"),
        pytest.param(0.0, 0.01, id="dq per record zero"),
        pytest.param(1.0, np.inf, id="bin width infinite"),
        pytest.param(1.0, -0.01, id="bin width negative"),
        pytest.param(50.0, 0.01, id="fewer than four records"),
    ],
)
def test_quantisation_ripple_degenerate(
    dq_per_record: float, bin_width_v: float
) -> None:
    """
    No ripple is reported when it cannot be estimated.

    Either the record charge or bin width is unusable, or the curve holds too few records to compare.
    """
    ripple = signal.quantisation_ripple(
        RIPPLE_V,
        RIPPLE_Y,
        dq_per_record=dq_per_record,
        bin_width_V=bin_width_v,
        smooth_kernel=1,
    )
    np.testing.assert_array_equal(ripple, np.zeros(101))


def test_quantisation_ripple_short_curve() -> None:
    """No ripple is reported for a curve with too few bins to estimate it from."""
    ripple = signal.quantisation_ripple(
        RIPPLE_V[:7], RIPPLE_Y[:7], dq_per_record=0.1, bin_width_V=0.01, smooth_kernel=0
    )
    np.testing.assert_array_equal(ripple, np.zeros(7))


def test_quantisation_ripple_scales_with_record_charge() -> None:
    """Fewer, larger records per bin quantise more coarsely, so the null model ripples more."""
    fine = signal.quantisation_ripple(
        RIPPLE_V, RIPPLE_Y, dq_per_record=0.013, bin_width_V=0.01, smooth_kernel=1
    )
    coarse = signal.quantisation_ripple(
        RIPPLE_V, RIPPLE_Y, dq_per_record=0.7, bin_width_V=0.01, smooth_kernel=1
    )
    assert fine.shape == coarse.shape == RIPPLE_V.shape
    assert (fine >= 0).all()
    assert np.median(coarse[10:-10]) > np.median(fine[10:-10])


def test_quantisation_ripple_ignores_sign() -> None:
    """Test ``signal.quantisation_ripple()`` ignores the sign of second ripple."""
    positive = signal.quantisation_ripple(
        RIPPLE_V,
        RIPPLE_Y,
        dq_per_record=0.7,
        bin_width_V=0.01,
        smooth_kernel=2,
        window_bins=11,
    )
    negative = signal.quantisation_ripple(
        RIPPLE_V,
        -RIPPLE_Y,
        dq_per_record=0.7,
        bin_width_V=0.01,
        smooth_kernel=2,
        window_bins=11,
    )
    np.testing.assert_array_equal(positive, negative)


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        pytest.param("Charge", 1.0, id="Charge"),
        pytest.param("charge", 1.0, id="lower case"),
        pytest.param("CHARGE_CC", 1.0, id="prefix"),
        pytest.param("Discharge", -1.0, id="Discharge"),
        pytest.param("Rest", -1.0, id="other label"),
        pytest.param(None, -1.0, id="None"),
    ],
)
def test_dqdv_sign(step: object, expected: float) -> None:
    """Test correct sign is returned by ``signal.dqdv_sign()``."""
    assert signal.dqdv_sign(step) == expected


def test_rebin_dqdv_weighted_mean() -> None:
    """Within a bin the value is the |dV|-weighted mean, so a record spanning more voltage counts for more."""
    voltage = np.array([3.000, 3.0001, 3.0002, 3.0012])
    dqdv = np.array([10.0, 1000.0, 1000.0, 10.0])
    v_binned, y_binned = signal.rebin_dqdv(
        voltage, dqdv, bin_width_mV=2.0, weighted=True
    )
    np.testing.assert_allclose(v_binned, [3.001])
    spans = np.array([0.00005, 0.0001, 0.00055, 0.0005])
    assert y_binned[0] == pytest.approx(np.sum(dqdv * spans) / spans.sum())


def test_rebin_dqdv_unweighted_mean() -> None:
    """Test ``signal.rebin_dqdv()`` with unweighted mean."""
    voltage = np.array([3.000, 3.0001, 3.0002, 3.0012])
    dqdv = np.array([10.0, 1000.0, 1000.0, 10.0])
    _v, y_binned = signal.rebin_dqdv(voltage, dqdv, bin_width_mV=2.0, weighted=False)
    assert y_binned[0] == pytest.approx(505.0)


def test_rebin_dqdv_uses_module_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test ``signal.rebin_dqdv()`` uses module defaults."""
    voltage = np.array([3.000, 3.0001, 3.0002, 3.0012])
    dqdv = np.array([10.0, 1000.0, 1000.0, 10.0])
    monkeypatch.setattr(signal, "REBIN_WEIGHTED", False)
    assert signal.rebin_dqdv(voltage, dqdv)[1][0] == pytest.approx(505.0)


def test_rebin_dqdv_drops_empty_bins() -> None:
    """Test ``signa.rebin_dqdv()`` drops empty bins."""
    voltage = np.array([3.0, 3.001, 3.010, 3.011])
    v_binned, y_binned = signal.rebin_dqdv(voltage, np.ones(4), bin_width_mV=2.0)
    np.testing.assert_allclose(v_binned, [3.001, 3.011])
    np.testing.assert_allclose(y_binned, [1.0, 1.0])


def test_rebin_dqdv_stationary_bin_uses_mean() -> None:
    """Where the only finite records in a bin have no voltage span, the plain mean of them is used."""
    voltage = np.array([2.99, 3.0, 3.0, 3.0, 3.0, 3.01])
    dqdv = np.array([1.0, np.nan, 2.0, 4.0, np.nan, 1.0])
    v_binned, y_binned = signal.rebin_dqdv(voltage, dqdv)
    np.testing.assert_allclose(v_binned, [2.991, 3.001, 3.009])
    np.testing.assert_allclose(y_binned, [1.0, 3.0, 1.0])


def test_rebin_dqdv_single_voltage() -> None:
    """Every record at one voltage gives a single edge and so no bins."""
    v_binned, y_binned = signal.rebin_dqdv(np.full(3, 3.0), np.ones(3))
    assert v_binned.size == y_binned.size == 0


def test_rebin_dqdv_non_finite_bin() -> None:
    """A bin holding only NaN stays NaN, rather than becoming zero, and does not contaminate the other bins."""
    _v, y_binned = signal.rebin_dqdv(
        np.array([3.0, 3.0005, 3.0100]), np.array([np.nan, np.nan, 1.0])
    )
    assert np.isnan(y_binned[0])
    assert y_binned[-1] == 1.0


def _two_plateaux() -> tuple[np.ndarray, np.ndarray]:
    """
    Build V(Q) with plateaux at 3.5 V and 3.9 V joined by a steep rise.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Voltages and capacities.
    """
    capacity = np.linspace(0.0, 100.0, 201)
    voltage = np.interp(
        capacity,
        [0, 5, 35, 45, 55, 65, 95, 100],
        [3.3, 3.49, 3.51, 3.7, 3.89, 3.89, 3.91, 4.1],
    )
    return voltage, capacity


def test_plateau_structure_two_plateaux() -> None:
    """Check ``flattest_V``, ``second_flattest_V`` and ``separation_mV`` are correct."""
    voltage, capacity = _two_plateaux()
    result = signal.plateau_structure(voltage, capacity)
    flattest = {round(result["flattest_V"], 1), round(result["second_flattest_V"], 1)}
    assert flattest == {3.5, 3.9}
    assert result["separation_mV"] == pytest.approx(
        abs(result["second_flattest_V"] - result["flattest_V"]) * 1000.0
    )
    assert result["separation_mV"] > 300.0


def test_plateau_structure_order_of_records() -> None:
    """Records are ordered by capacity first, so acquisition order does not matter."""
    voltage, capacity = _two_plateaux()
    order = np.random.default_rng(3).permutation(voltage.size)
    assert signal.plateau_structure(
        voltage[order], capacity[order]
    ) == signal.plateau_structure(voltage, capacity)


def test_plateau_structure_counts_minima() -> None:
    """A slope of 2 + cos(4 pi Q / 100) flattens twice, at Q = 25 and 75, 100 mV apart."""
    capacity = np.linspace(0.0, 100.0, 400)
    slope = 2.0 + np.cos(2 * np.pi * 2 * capacity / 100.0)
    voltage = (
        3.0
        + np.concatenate(
            [[0.0], np.cumsum(0.5 * (slope[1:] + slope[:-1]) * np.diff(capacity))]
        )
        / 1000.0
    )
    result = signal.plateau_structure(voltage, capacity)
    assert result["n_minima"] == 2
    assert result["separation_mV"] == pytest.approx(100.0, abs=5.0)


def test_plateau_structure_too_few_records() -> None:
    """Check return values are ``NaN``/``0`` when there are too few records."""
    voltage = np.linspace(3.0, 4.0, 25)
    voltage[:10] = np.nan
    result = signal.plateau_structure(voltage, np.linspace(0.0, 100.0, 25))
    assert np.isnan(result["flattest_V"])
    assert np.isnan(result["second_flattest_V"])
    assert np.isnan(result["separation_mV"])
    assert result["n_minima"] == 0


def test_rebin_sensitivity_real_peak_is_stable() -> None:
    """Test sensitivity when peak is stable."""
    voltage = np.linspace(3.0, 4.0, 2001)
    dqdv = 100.0 * np.exp(-0.5 * ((voltage - 3.5) / 0.05) ** 2)
    result = signal.rebin_sensitivity(voltage, dqdv)
    assert result["widths"] == [1.0, 2.0, 4.0]
    assert (
        len(result["apex_V"]) == len(result["apex_height"]) == len(result["area"]) == 3
    )
    assert result["apex_V"] == pytest.approx([3.5, 3.5, 3.5], abs=0.003)
    assert result["area"] == pytest.approx(
        [100.0 * 0.05 * np.sqrt(2 * np.pi)] * 3, rel=0.01
    )
    assert result["apex_stable"]
    assert result["area_stable"]


def test_rebin_sensitivity_unstable_apex() -> None:
    """Two near-equal peaks 40 mV apart swap places as the bins coarsen."""
    voltage = np.linspace(3.0, 4.0, 2001)
    dqdv = np.where(np.isclose(voltage, 3.300, atol=1e-4), 100.0, 1.0) + np.where(
        (voltage > 3.338) & (voltage < 3.346), 60.0, 0.0
    )
    result = signal.rebin_sensitivity(voltage, dqdv, widths=(0.5, 8.0))
    assert result["apex_spread_mV"] > 10.0
    assert not result["apex_stable"]


def test_rebin_sensitivity_too_few_bins() -> None:
    """Test that ``NaN``/``0`` are returned when there are too few bins."""
    result = signal.rebin_sensitivity(np.array([3.0, 3.0005]), np.array([1.0, 2.0]))
    assert all(np.isnan(result["apex_V"]))
    assert np.isnan(result["apex_spread_mV"])
    assert np.isnan(result["area_spread_frac"])
    assert not result["apex_stable"]
    assert not result["area_stable"]


def _plateau_charge(
    dqdv: list[float],
    current: list[float] | None = None,
    capacity: list[float] | None = None,
) -> pd.DataFrame:
    """
    Build a six-record charge whose voltage steps backwards at records 2 and 4.

    Parameters
    ----------
    dqdv : list[float]
        The dQ/dV of each record.
    current : list[float] | None
        Current of each record; constant if None.
    capacity : list[float] | None
        Capacity of each record; rising if None.

    Returns
    -------
    pd.DataFrame
        The half-cycle.
    """
    return pd.DataFrame(
        {
            "Voltage": [3.000, 3.001, 3.0005, 3.002, 3.0015, 3.003],
            "dQ/dV": dqdv,
            "Current(A)": current or [0.1] * 6,
            "Charge_Capacity": capacity or [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )


WOBBLE = [10.0, 10.0, -500.0, 10.0, -400.0, 10.0]


def test_orient_dqdv_corrects_backward_records() -> None:
    """Correction of dqdv when orientation is backwards."""
    df = _plateau_charge(WOBBLE)
    out, n = signal.orient_dqdv(df, 1.0, capacity_col="Charge_Capacity")
    assert n == 2
    np.testing.assert_array_equal(out["dQ/dV"], [10.0, 10.0, 500.0, 10.0, 400.0, 10.0])
    np.testing.assert_array_equal(df["dQ/dV"], WOBBLE)  # input untouched


def test_orient_dqdv_current_reversal_is_kept() -> None:
    """Test orientation with current reversal."""
    df = _plateau_charge(WOBBLE, current=[0.1, 0.1, -0.1, 0.1, 0.1, 0.1])
    out, n = signal.orient_dqdv(df, 1.0)
    assert n == 1
    assert out["dQ/dV"][2] == -500.0


def test_orient_dqdv_falling_capacity_is_kept() -> None:
    """Test orientation when falling and capacity is kept."""
    df = _plateau_charge(WOBBLE, capacity=[0.0, 1.0, 2.0, 3.0, 2.5, 5.0])
    out, n = signal.orient_dqdv(df, 1.0, capacity_col="Charge_Capacity")
    assert n == 1
    assert out["dQ/dV"][4] == -400.0


def test_orient_dqdv_target_from_total_when_few_forward() -> None:
    """With fewer than three forward records the sign of the summed dQ/dV is the target."""
    df = pd.DataFrame(
        {"Voltage": [3.0, 3.001, 3.0005, 3.0001], "dQ/dV": [-10.0, -10.0, 5.0, 5.0]}
    )
    out, n = signal.orient_dqdv(df, 1.0)
    assert n == 2
    np.testing.assert_array_equal(out["dQ/dV"], [-10.0, -10.0, -5.0, -5.0])


@pytest.mark.parametrize(
    "df",
    [
        pytest.param(_plateau_charge(WOBBLE).head(2), id="fewer than three records"),
        pytest.param(_plateau_charge([np.nan] * 6), id="no finite dQ/dV"),
        pytest.param(_plateau_charge([0.0] * 6), id="no sign to target"),
        pytest.param(_plateau_charge([10.0] * 6), id="nothing to correct"),
    ],
)
def test_orient_dqdv_unchanged(df: pd.DataFrame) -> None:
    """A half-cycle that needs no sign correction, or gives no basis for one, is handed back untouched."""
    out, n = signal.orient_dqdv(df, 1.0)
    assert n == 0
    assert out is df


def test_orient_dqdv_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turning off ``ORIENT_PLATEAU_RECORDS`` leaves alone signs that would otherwise be corrected."""
    monkeypatch.setattr(signal, "ORIENT_PLATEAU_RECORDS", False)
    df = _plateau_charge(WOBBLE)
    out, n = signal.orient_dqdv(df, 1.0)
    assert n == 0
    assert out is df


@pytest.mark.parametrize(
    ("mask", "expected"),
    [
        pytest.param([False, True, True], 2, id="trailing two"),
        pytest.param([True, True, False], 0, id="ends false"),
        pytest.param([True, True, True], 3, id="all true"),
        pytest.param([], 0, id="empty"),
    ],
)
def test_trailing_run(mask: list[bool], expected: int) -> None:
    """Only the unbroken run of True values at the very end is counted, not True values earlier on."""
    assert signal._trailing_run(mask) == expected


def _cv_step(
    current: list[float] | None, voltage: list[float] | None = None
) -> pd.DataFrame:
    """
    Build a half-cycle frame with an optional current column.

    Parameters
    ----------
    current : list[float] | None
        Current of each record, or None for no current column.
    voltage : list[float] | None
        Voltage of each record; a steady rise if None.

    Returns
    -------
    pd.DataFrame
        The half-cycle.
    """
    n = len(current) if current is not None else len(voltage or [])
    data: dict[str, list[float]] = {
        "Voltage": voltage or list(np.linspace(3.0, 4.2, n))
    }
    if current is not None:
        data["Current(A)"] = current
    return pd.DataFrame(data)


def test_strip_cv_hold_current_decay() -> None:
    """A constant-voltage hold is recognised by its falling current, and only those final records are removed."""
    df = _cv_step([0.1] * 7 + [0.08, 0.05, 0.02])
    out, n, how = signal.strip_cv_hold(df)
    assert (n, how) == (3, "current decay")
    assert len(out) == 7


def test_strip_cv_hold_no_hold() -> None:
    """A step at constant current throughout has no hold, so nothing is removed."""
    df = _cv_step([0.1] * 10)
    out, n, how = signal.strip_cv_hold(df)
    assert (n, how) == (0, "current decay")
    assert out is df


def test_strip_cv_hold_short_tail_kept() -> None:
    """A decay shorter than CV_MIN_POINTS is not a hold."""
    df = _cv_step([0.1] * 8 + [0.05, 0.02])
    _out, n, _how = signal.strip_cv_hold(df)
    assert n == 0


def test_strip_cv_hold_acquisition_order() -> None:
    """The hold is the LAST records in time, whatever order the frame arrives in."""
    df = _cv_step([0.1] * 7 + [0.08, 0.05, 0.02]).iloc[::-1]
    out, n, _how = signal.strip_cv_hold(df)
    assert n == 3
    assert list(out.index) == list(range(7))


def test_strip_cv_hold_voltage_stall() -> None:
    """Without a current column, the hold is recognised by the voltage coming to a near standstill."""
    voltage = [3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.6001, 3.6002, 3.6003]
    out, n, how = signal.strip_cv_hold(_cv_step(None, voltage))
    assert (n, how) == (3, "voltage stall")
    assert len(out) == 7


def test_strip_cv_hold_voltage_no_stall() -> None:
    """Without a current column, a voltage that keeps moving to the end is not mistaken for a hold."""
    _out, n, how = signal.strip_cv_hold(_cv_step(None, list(np.linspace(3.0, 4.0, 10))))
    assert (n, how) == (0, "voltage stall")


def test_strip_cv_hold_no_criterion() -> None:
    """
    Nothing is removed when there is no current and the voltage never moves.

    A hold cannot be told apart from the rest of the step, and the method reported says so.
    """
    df = _cv_step(None, [3.0] * 10)
    out, n, how = signal.strip_cv_hold(df)
    assert (n, how) == (0, "no criterion")
    assert out is df


def test_strip_cv_hold_falls_back_without_finite_current() -> None:
    """A current column with too few finite values is ignored in favour of the voltage."""
    voltage = [3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.6001, 3.6002, 3.6003]
    df = _cv_step(None, voltage).assign(**{"Current(A)": [np.nan] * 10})
    _out, n, how = signal.strip_cv_hold(df)
    assert (n, how) == (3, "voltage stall")


@pytest.mark.parametrize("exclude", [True, False])
def test_strip_cv_hold_off(exclude: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Off when disabled, or when there are fewer than 2 x CV_MIN_POINTS records."""
    monkeypatch.setattr(signal, "EXCLUDE_CV_HOLD", exclude)
    df = _cv_step([0.1] * 5) if exclude else _cv_step([0.1] * 7 + [0.08, 0.05, 0.02])
    out, n, how = signal.strip_cv_hold(df)
    assert (n, how) == (0, "off")
    assert out is df


def _reversal(
    charge: float, span_mv: float, *, at_full_current: bool
) -> signal.Reversal:
    """
    Build a reversal with the given charge, span and current state.

    Parameters
    ----------
    charge : float
        Charge passed, in mAh/g.
    span_mv : float
        Voltage excursion in mV.
    at_full_current : bool
        Whether the current was at full constant current.

    Returns
    -------
    signal.Reversal
        The reversal.
    """
    return signal.Reversal(
        i0=0,
        i1=1,
        charge=charge,
        v_start=3.0,
        v_end=3.0 - span_mv / 1000.0,
        span_mV=span_mv,
        seconds=1.0,
        at_full_current=at_full_current,
        n_records=2,
    )


def test_reversal_fields() -> None:
    """A reversal keeps the values it was given and converts to a dictionary, as needed to export it."""
    reversal = _reversal(0.5, 2.0, at_full_current=True)
    assert reversal.v_end == pytest.approx(2.998)
    assert dataclasses.asdict(reversal)["span_mV"] == 2.0


def test_half_cycle_signal_defaults() -> None:
    """
    A half-cycle that has not been processed looks empty rather than measured.

    Arrays are empty and measurements are NaN, so that a missing result cannot be read as a genuine zero.
    """
    sig = signal.HalfCycleSignal(cycle=1, step="Charge", direction=1.0)
    for name in ("voltage", "dqdv_raw", "dqdv", "occupancy"):
        assert getattr(sig, name).size == 0
    assert np.isnan(sig.capacity)
    assert np.isnan(sig.bin_width_mV)
    assert np.isnan(sig.charge_outside_window)
    assert sig.cv_method == "off"
    assert sig.rebin_at_phase is None
    assert not sig.reversals
    assert sig.reversed_charge_at_current == 0.0
    assert sig.widest_reversal_mV == 0.0


def test_half_cycle_signal_defaults_not_shared() -> None:
    """Each instance gets its own default list."""
    first = signal.HalfCycleSignal(cycle=1, step="Charge", direction=1.0)
    first.reversals.append(_reversal(1.0, 1.0, at_full_current=True))
    assert not signal.HalfCycleSignal(cycle=2, step="Charge", direction=1.0).reversals


def test_half_cycle_signal_reversal_summaries() -> None:
    """Reversed charge counts only reversals at full current, but the widest reversal considers all of them."""
    sig = signal.HalfCycleSignal(
        cycle=1,
        step="Charge",
        direction=1.0,
        reversals=[
            _reversal(0.5, 2.0, at_full_current=True),
            _reversal(0.25, 7.5, at_full_current=False),
            _reversal(1.0, 1.0, at_full_current=True),
        ],
    )
    assert sig.reversed_charge_at_current == pytest.approx(1.5)
    assert sig.widest_reversal_mV == 7.5


def _reversing_step(direction: float = 1.0) -> pd.DataFrame:
    """
    Build a ten-record half-cycle that reverses twice: once for one step at full current, once for two while tapering.

    Parameters
    ----------
    direction : float
        +1 for a rising half-cycle, -1 to mirror it into a falling one.

    Returns
    -------
    pd.DataFrame
        The half-cycle with ``Voltage``, ``Current(A)``, ``Charge_Capacity`` and ``Time``.
    """
    voltage = np.array([3.00, 3.01, 3.02, 3.015, 3.03, 3.04, 3.05, 3.045, 3.042, 3.06])
    return pd.DataFrame(
        {
            "Voltage": voltage if direction > 0 else 7.0 - voltage,
            "Current(A)": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.1],
            "Charge_Capacity": np.arange(10.0),
            "Time": [f"00:00:{s:02d}" for s in range(0, 20, 2)],
        }
    )


@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_reversals(direction: float) -> None:
    """
    Each run of records moving the wrong way is reported once, with its charge, voltage span and duration.

    Only the first run is at full current. Charge and discharge are both tested because the wrong way differs
    between them.
    """
    found = signal.reversals(
        _reversing_step(direction), direction, capacity_col="Charge_Capacity"
    )
    assert [(r.i0, r.i1, r.n_records) for r in found] == [(2, 2, 1), (6, 7, 2)]
    first, second = found
    assert first.charge == pytest.approx(1.0)
    assert first.span_mV == pytest.approx(5.0)
    assert first.seconds == 2.0
    assert first.at_full_current
    assert second.charge == pytest.approx(2.0)
    assert second.span_mV == pytest.approx(8.0)
    assert second.seconds == 4.0
    assert not second.at_full_current


def test_reversals_without_optional_columns() -> None:
    """Reversals are found from voltage alone; what cannot be measured without the other columns is NaN."""
    df = _reversing_step()[["Voltage"]]
    found = signal.reversals(df, 1.0, capacity_col="Charge_Capacity")
    assert len(found) == 2
    assert all(
        np.isnan(r.charge) and np.isnan(r.seconds) and not r.at_full_current
        for r in found
    )


def test_reversals_min_records() -> None:
    """Reversals shorter than ``min_records`` are left out, so that single-record noise can be ignored."""
    found = signal.reversals(_reversing_step(), 1.0, min_records=2)
    assert [(r.i0, r.i1) for r in found] == [(6, 7)]


def test_reversals_acquisition_order() -> None:
    """The frame is put back in index order before the runs are found."""
    df = _reversing_step()
    reordered = signal.reversals(df.iloc[::-1], 1.0, capacity_col="Charge_Capacity")
    assert reordered == signal.reversals(df, 1.0, capacity_col="Charge_Capacity")


@pytest.mark.parametrize(
    "df",
    [
        pytest.param(
            pd.DataFrame({"Voltage": [3.0, 2.9]}), id="fewer than three records"
        ),
        pytest.param(
            pd.DataFrame({"Voltage": np.linspace(3.0, 4.0, 10)}), id="monotonic"
        ),
    ],
)
def test_reversals_none(df: pd.DataFrame) -> None:
    """A voltage that only moves the right way has no reversals, and nor does a step too short to judge."""
    assert not signal.reversals(df, 1.0)


TRIM_V = np.linspace(3.0, 4.0, 201)


def _curve(
    cycle: int, step: str, dqdv: np.ndarray | None = None
) -> signal.HalfCycleSignal:
    """
    Build a half-cycle signal on ``TRIM_V``.

    Parameters
    ----------
    cycle : int
        Cycle number.
    step : str
        Step label.
    dqdv : np.ndarray | None
        The dQ/dV; flat at 100 if None.

    Returns
    -------
    signal.HalfCycleSignal
        The signal.
    """
    y = np.full(TRIM_V.size, 100.0) if dqdv is None else dqdv
    return signal.HalfCycleSignal(
        cycle=cycle,
        step=step,
        direction=1.0,
        voltage=TRIM_V.copy(),
        dqdv=y.copy(),
        dqdv_raw=y.copy(),
    )


def _rising_top() -> np.ndarray:
    """
    Build a dQ/dV that is flat but triples over the top 40 mV (two 20 mV bands), like the approach to a cut-off.

    Returns
    -------
    np.ndarray
        The dQ/dV on ``TRIM_V``.
    """
    return np.where(TRIM_V > 3.96, 300.0, 100.0)


def test_trim_terminals_fixed() -> None:
    """
    A fixed trim is taken only from the end where the half-cycle stopped.

    That is the top of a charge and the bottom of a discharge; the opposite end must keep its full range.
    """
    report = {
        (1, "Charge"): _curve(1, "Charge"),
        (1, "Discharge"): _curve(1, "Discharge"),
    }
    trims = signal.trim_terminals(report, terminal_trim_fixed_mv=50.0)
    assert trims == {"Charge": (0.0, 0.05), "Discharge": (0.05, 0.0)}
    assert report[(1, "Charge")].voltage.max() == pytest.approx(3.95)
    assert report[(1, "Charge")].voltage.min() == 3.0
    assert report[(1, "Discharge")].voltage.min() == pytest.approx(3.05)
    assert report[(1, "Discharge")].voltage.max() == 4.0


def test_trim_terminals_measured() -> None:
    """Measured, the step's median trim is applied to every half-cycle of that step."""
    report = {
        (1, "Charge"): _curve(1, "Charge", _rising_top()),
        (2, "Charge"): _curve(2, "Charge", _rising_top()),
        (3, "Charge"): _curve(3, "Charge"),
    }
    trims = signal.trim_terminals(report, terminal_trim_fixed_mv=None)
    assert trims["Charge"][0] == 0.0
    assert trims["Charge"][1] == pytest.approx(0.04)
    assert "Discharge" not in trims
    for sig in report.values():
        assert sig.voltage.max() <= 4.0 - 0.04 + 1e-9


def test_trim_terminals_measured_options() -> None:
    """A factor above the rise finds nothing to trim, and nothing is changed."""
    report = {(1, "Charge"): _curve(1, "Charge", _rising_top())}
    original = report[(1, "Charge")]
    trims = signal.trim_terminals(report, terminal_trim_fixed_mv=None, factor=5.0)
    assert trims == {"Charge": (0.0, 0.0)}
    assert report[(1, "Charge")] is original


def test_trim_terminals_min_points() -> None:
    """Half-cycles too short to measure are not measured; with none left the step is skipped."""
    report = {(1, "Charge"): _curve(1, "Charge", _rising_top())}
    assert not signal.trim_terminals(
        report, terminal_trim_fixed_mv=None, min_points=500
    )


def test_trim_terminals_no_half_cycles() -> None:
    """A dataset with no half-cycles gives no trims, rather than failing."""
    assert not signal.trim_terminals({}, terminal_trim_fixed_mv=75.0)


def test_terminal_trim_rising_top() -> None:
    """A charge rising over its top 40 mV trims 40 mV off the top and nothing off the bottom."""
    assert signal.terminal_trim(TRIM_V, _rising_top()) == pytest.approx((0.0, 0.04))


def test_terminal_trim_rising_bottom() -> None:
    """A discharge mirrored onto the low end trims the bottom instead; the sign of dQ/dV is ignored."""
    assert signal.terminal_trim(TRIM_V, -_rising_top()[::-1]) == pytest.approx(
        (0.04, 0.0)
    )


def test_terminal_trim_flat() -> None:
    """A curve that does not rise towards its ends has nothing to trim."""
    assert signal.terminal_trim(TRIM_V, np.full(TRIM_V.size, 100.0)) == (0.0, 0.0)


def test_terminal_trim_capped() -> None:
    """A rise covering most of the window is capped at max_fraction of the span."""
    dqdv = np.where(TRIM_V > 3.5, 300.0, 100.0)
    _low, high = signal.terminal_trim(TRIM_V, dqdv, max_fraction=0.1, factor=1.1)
    assert high <= 0.1 + 1e-9


def test_terminal_trim_options() -> None:
    """The caller can change how steep a rise must be to count, and how finely it is measured."""
    assert signal.terminal_trim(TRIM_V, _rising_top(), factor=5.0) == (0.0, 0.0)
    # 30 mV bands: the first is all rise, the second only a third of it, so one band is trimmed.
    assert signal.terminal_trim(TRIM_V, _rising_top(), band_mV=30.0) == pytest.approx(
        (0.0, 0.03)
    )


@pytest.mark.parametrize(
    ("voltage", "dqdv", "band"),
    [
        pytest.param(TRIM_V[:39], _rising_top()[:39], None, id="fewer than 40 points"),
        pytest.param(TRIM_V, _rising_top()[:-1], None, id="mismatched lengths"),
        pytest.param(TRIM_V, _rising_top(), 0.0, id="zero band"),
        pytest.param(TRIM_V, np.zeros(TRIM_V.size), None, id="zero interior"),
        pytest.param(TRIM_V[::-1], _rising_top(), None, id="falling axis"),
    ],
)
def test_terminal_trim_degenerate(
    voltage: np.ndarray, dqdv: np.ndarray, band: float | None
) -> None:
    """Nothing is trimmed when the curve or the band width cannot support a measurement."""
    assert signal.terminal_trim(voltage, dqdv, band_mV=band) == (0.0, 0.0)


def test_apply_terminal_trim() -> None:
    """
    Trimming shortens the curve at both ends but leaves the measured capacity alone.

    The capacity is what the cell delivered, whether or not the curve still shows all of it. The original signal is
    not modified.
    """
    sig = _curve(1, "Charge", _rising_top())
    sig.capacity = 123.0
    trimmed = signal.apply_terminal_trim(sig, 0.1, 0.04)
    assert trimmed is not sig
    assert trimmed.voltage.min() == pytest.approx(3.1)
    assert trimmed.voltage.max() == pytest.approx(3.96)
    assert trimmed.voltage.size == trimmed.dqdv.size == trimmed.dqdv_raw.size
    np.testing.assert_array_equal(trimmed.dqdv, 100.0)
    assert trimmed.capacity == 123.0
    assert sig.voltage.size == TRIM_V.size  # original untouched


def test_apply_terminal_trim_misaligned_raw() -> None:
    """A raw curve not aligned with the voltage is left as it is."""
    sig = _curve(1, "Charge")
    sig.dqdv_raw = np.arange(5.0)
    trimmed = signal.apply_terminal_trim(sig, 0.0, 0.1)
    np.testing.assert_array_equal(trimmed.dqdv_raw, np.arange(5.0))


@pytest.mark.parametrize(
    ("low", "high", "empty"),
    [
        pytest.param(0.0, 0.0, False, id="nothing to trim"),
        pytest.param(-0.1, 0.0, False, id="negative span"),
        pytest.param(0.5, 0.48, False, id="fewer than ten points left"),
        pytest.param(0.1, 0.1, True, id="no curve"),
    ],
)
def test_apply_terminal_trim_unchanged(low: float, high: float, empty: bool) -> None:
    """The signal is returned as it was when there is nothing to trim or too little would be left."""
    sig = (
        signal.HalfCycleSignal(cycle=1, step="Charge", direction=1.0)
        if empty
        else _curve(1, "Charge")
    )
    assert signal.apply_terminal_trim(sig, low, high) is sig


def _half_cycle_rows(
    cycle: int, step: str, voltage: np.ndarray, capacity: np.ndarray | None = None
) -> list[dict[str, object]]:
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
    capacity : np.ndarray | None
        Capacity of each record; rising evenly to 100 mAh/g if None.

    Returns
    -------
    list[dict[str, object]]
        One dict per record.
    """
    q = np.linspace(0.0, 100.0, voltage.size) if capacity is None else capacity
    q_col = "Charge_Capacity" if step == "Charge" else "Discharge_Capacity"
    other = "Discharge_Capacity" if step == "Charge" else "Charge_Capacity"
    return [
        {
            "Cycle": cycle,
            "Step": step,
            "Voltage": float(v),
            q_col: float(c),
            other: 0.0,
            "dQ/dV": 100.0 if step == "Charge" else -100.0,
            "Current(A)": 0.001 if step == "Charge" else -0.001,
        }
        for v, c in zip(voltage, q, strict=True)
    ]


def test_voltage_window(make_dataset: Callable[..., classes.Dataset]) -> None:
    """The window is the full voltage range less a margin at each end, 50 mV unless the caller says otherwise."""
    dataset = make_dataset(_half_cycle_rows(1, "Charge", np.linspace(3.0, 4.0, 30)))
    assert signal.voltage_window(dataset) == pytest.approx((3.05, 3.95))
    assert signal.voltage_window(dataset, voltage_trim_mV=100) == pytest.approx(
        (3.1, 3.9)
    )


def test_voltage_window_narrow_falls_back(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """A window that the trim would close up is trimmed by 10 mV instead."""
    dataset = make_dataset(_half_cycle_rows(1, "Charge", np.linspace(3.0, 3.08, 30)))
    assert signal.voltage_window(dataset) == pytest.approx((3.01, 3.07))


def test_voltage_window_no_clean_frame(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """Asking for a window before the data have been cleaned gives a clear error."""
    dataset = make_dataset(_half_cycle_rows(1, "Charge", np.linspace(3.0, 4.0, 30)))
    dataset.clean_df = None
    with pytest.raises(ValueError, match="no cleaned data"):
        signal.voltage_window(dataset)


def _raw_step(n: int = 400, step: str = "Charge") -> pd.DataFrame:
    """
    Build a raw half-cycle with a Gaussian dQ/dV peak at 3.5 V and constant current.

    Parameters
    ----------
    n : int
        Number of records.
    step : str
        ``Charge`` (rising voltage) or ``Discharge`` (falling).

    Returns
    -------
    pd.DataFrame
        Records with ``Voltage``, ``dQ/dV``, ``Current(A)`` and the step's capacity column.
    """
    voltage = np.linspace(3.0, 4.0, n)
    peak = 100.0 * np.exp(-0.5 * ((voltage - 3.5) / 0.05) ** 2) + 10.0
    capacity = np.concatenate(
        [[0.0], np.cumsum(0.5 * (peak[1:] + peak[:-1]) * np.diff(voltage))]
    )
    if step == "Discharge":
        voltage = voltage[::-1]
    q_col = "Charge_Capacity" if step == "Charge" else "Discharge_Capacity"
    return pd.DataFrame(
        {"Voltage": voltage, "dQ/dV": peak, "Current(A)": 0.001, q_col: capacity}
    )


HIST_PARAMS: signal.PreprocessParams = {
    "dqdv_method": "histogram",
    "histogram_bin_mV": 5.0,
    "histogram_smooth_bins": 1,
}
DERIV_PARAMS: signal.PreprocessParams = {
    "dqdv_method": "derivative",
    "smoothing_window": 5,
    "polyorder": 3,
    "spike_removal": True,
    "spike_window_size": 5,
    "spike_threshold_multiplier": 3.0,
}


@pytest.mark.parametrize(("step", "sign"), [("Charge", 1.0), ("Discharge", -1.0)])
def test_preprocess_half_cycle_histogram(step: str, sign: float) -> None:
    """
    The histogram path finds a known peak at 3.5 V, positive on charge and negative on discharge.

    It should do so without despiking or re-signing any records, neither of which this path needs.
    """
    direction = 1.0 if step == "Charge" else -1.0
    curve, info = signal.preprocess_half_cycle(
        _raw_step(step=step),
        HIST_PARAMS,
        direction=direction,
        window=(3.05, 3.95),
        step=step,
    )
    assert curve is not None
    assert curve["voltage"].size == curve["dqdv"].size == curve["dqdv_raw"].size
    assert curve["voltage"].min() > 3.05
    assert curve["voltage"].max() < 3.95
    assert np.sign(curve["dqdv"][np.argmax(np.abs(curve["dqdv"]))]) == sign
    assert curve["voltage"][np.argmax(np.abs(curve["dqdv"]))] == pytest.approx(
        3.5, abs=0.01
    )
    assert info["dqdv_method"] == "histogram"
    assert info["bin_width_mV"] == 5.0
    assert info["raw_n"] == 400
    assert info["n_spikes"] == info["n_oriented"] == 0
    assert info["charge_outside_window"] > 0
    assert info["note"] == ""


def test_preprocess_half_cycle_rebin_at_phase() -> None:
    """The closure rebuilds the same curve at phase zero, and a shifted grid otherwise."""
    curve, _info = signal.preprocess_half_cycle(
        _raw_step(), HIST_PARAMS, direction=1.0, window=(3.05, 3.95), step="Charge"
    )
    assert curve is not None
    voltage, dqdv = curve["rebin_at_phase"](0.0)
    np.testing.assert_array_equal(voltage, curve["voltage"])
    np.testing.assert_array_equal(dqdv, curve["dqdv"])
    shifted, _ = curve["rebin_at_phase"](0.5)
    assert shifted[0] == pytest.approx(curve["voltage"][0] - 0.0025)


def test_preprocess_half_cycle_histogram_capacity_from_step() -> None:
    """Without capacity_col the column is chosen from the step label."""
    curve, _info = signal.preprocess_half_cycle(
        _raw_step(step="Discharge"),
        HIST_PARAMS,
        direction=-1.0,
        window=(3.05, 3.95),
        step="Discharge",
    )
    assert curve is not None


def test_preprocess_half_cycle_histogram_no_capacity() -> None:
    """The histogram path cannot run without a capacity column, and the note names the one that is missing."""
    df = _raw_step().drop(columns="Charge_Capacity")
    curve, info = signal.preprocess_half_cycle(
        df, HIST_PARAMS, direction=1.0, window=(3.0, 4.0), step="Charge"
    )
    assert curve is None
    assert info["note"] == "no Charge_Capacity column for the histogram path"


def test_preprocess_half_cycle_histogram_too_few_bins() -> None:
    """A window too narrow to hold a useful number of bins gives no curve and a note saying why."""
    curve, info = signal.preprocess_half_cycle(
        _raw_step(), HIST_PARAMS, direction=1.0, window=(3.5, 3.51), step=None
    )
    assert curve is None
    assert info["note"] == "too few filled bins for a curve"


def test_preprocess_half_cycle_derivative() -> None:
    """The derivative path removes an obvious spike, smooths the curve and returns it in order of voltage."""
    df = _raw_step()
    df.loc[100, "dQ/dV"] = 1e6  # a spike
    curve, info = signal.preprocess_half_cycle(
        df,
        DERIV_PARAMS,
        direction=1.0,
        window=(3.05, 3.95),
        capacity_col="Charge_Capacity",
    )
    assert curve is not None
    assert "occupancy" not in curve
    assert info["dqdv_method"] == "derivative"
    assert info["n_spikes"] >= 1
    assert info["smoothed"]
    assert curve["dqdv"].max() < 1e5
    assert curve["voltage"].min() >= 3.05
    assert np.all(np.diff(curve["voltage"]) >= 0)


def test_preprocess_half_cycle_derivative_rebin_and_second_smooth() -> None:
    """
    Rebinning sets the number of points on the curve, and a second smooth does not change it.

    A 0.9 V window in 20 mV bins gives 45 points. Despiking is switched off, so no spikes may be reported.
    """
    params: signal.PreprocessParams = {
        **DERIV_PARAMS,
        "spike_removal": False,
        "rebin_width_mV": 20.0,
        "second_smooth_window": 5,
    }
    curve, info = signal.preprocess_half_cycle(
        _raw_step(), params, direction=1.0, window=(3.05, 3.95)
    )
    assert curve is not None
    assert curve["voltage"].size == 45
    assert info["n_spikes"] == 0


def test_preprocess_half_cycle_derivative_too_few_points() -> None:
    """A window holding fewer than five records gives no curve and a note saying why."""
    curve, info = signal.preprocess_half_cycle(
        _raw_step(), DERIV_PARAMS, direction=1.0, window=(3.5, 3.505)
    )
    assert curve is None
    assert info["note"] == "fewer than 5 points after trimming"


def test_preprocess_half_cycle_default_method(monkeypatch: pytest.MonkeyPatch) -> None:
    """The module's ``DQDV_METHOD`` decides the path when the parameters do not name one."""
    monkeypatch.setattr(signal, "DQDV_METHOD", "derivative")
    _, info = signal.preprocess_half_cycle(
        _raw_step(), {}, direction=1.0, window=(3.05, 3.95)
    )
    assert info["dqdv_method"] == "derivative"


def test_preprocess_half_cycle_bad_method() -> None:
    """A misspelt or unsupported method is an error, rather than silently using the default."""
    with pytest.raises(ValueError, match="dqdv_method must be one of"):
        signal.preprocess_half_cycle(
            _raw_step(), {"dqdv_method": "fourier"}, direction=1.0, window=(3.0, 4.0)
        )


def _two_half_cycles(make_dataset: Callable[..., classes.Dataset]) -> classes.Dataset:
    """
    Build a dataset of one charge (3.0 -> 4.0 V) and one discharge (4.0 -> 3.0 V), 200 records each.

    Parameters
    ----------
    make_dataset : Callable[..., classes.Dataset]
        The ``make_dataset`` fixture.

    Returns
    -------
    classes.Dataset
        The dataset.
    """
    up = np.linspace(3.0, 4.0, 200)
    return make_dataset(
        _half_cycle_rows(1, "Charge", up) + _half_cycle_rows(1, "Discharge", up[::-1])
    )


@pytest.mark.parametrize(("step", "direction"), [("Charge", 1.0), ("Discharge", -1.0)])
def test_half_cycle_report_histogram(
    step: str, direction: float, make_dataset: Callable[..., classes.Dataset]
) -> None:
    """
    A histogram report brings together the curve, its bin details and the facts about the half-cycle.

    The window is not given, so it must be taken from the dataset. The sign of the curve must follow the step.
    """
    dataset = _two_half_cycles(make_dataset)
    sig = signal.half_cycle_report(
        dataset, 1, step, {"dqdv_method": "histogram", "histogram_bin_mV": 10.0}
    )
    assert (sig.cycle, sig.step, sig.direction) == (1, step, direction)
    assert sig.n_records_raw == 200
    assert sig.dqdv_method == "histogram"
    assert sig.bin_width_mV == 10.0
    assert sig.voltage.size == sig.dqdv.size == sig.occupancy.size > 5
    assert np.sign(np.median(sig.dqdv)) == direction
    assert sig.voltage.min() >= 3.05
    assert sig.voltage.max() <= 3.95
    assert sig.rebin_at_phase is not None
    assert sig.charge_outside_window > 0
    assert not sig.reversals
    assert sig.note == ""


def test_half_cycle_report_derivative(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """A derivative report keeps to the window it is given and leaves the histogram-only fields unset."""
    dataset = _two_half_cycles(make_dataset)
    sig = signal.half_cycle_report(
        dataset,
        1,
        "Charge",
        {"dqdv_method": "derivative", "smoothing_window": 5},
        window=(3.2, 3.8),
    )
    assert sig.dqdv_method == "derivative"
    assert sig.voltage.min() >= 3.2
    assert sig.voltage.max() <= 3.8
    assert sig.occupancy.size == 0
    assert sig.rebin_at_phase is None
    assert np.isnan(sig.bin_width_mV)
    assert sig.smoothed


def test_half_cycle_report_no_curve(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """A half-cycle with no curve is still reported, with its record count and the reason."""
    dataset = _two_half_cycles(make_dataset)
    sig = signal.half_cycle_report(
        dataset, 1, "Charge", {"dqdv_method": "derivative"}, window=(5.0, 6.0)
    )
    assert sig.voltage.size == 0
    assert sig.note == "fewer than 5 points after trimming"
    assert sig.n_records_raw == 200


def test_half_cycle_report_reversals(
    make_dataset: Callable[..., classes.Dataset],
) -> None:
    """A backwards step in the raw voltage is found and its position recorded in the report."""
    voltage = np.linspace(3.0, 4.0, 200)
    voltage[100] = voltage[98]  # one step backwards
    dataset = make_dataset(_half_cycle_rows(1, "Charge", voltage))
    sig = signal.half_cycle_report(dataset, 1, "Charge", {"dqdv_method": "histogram"})
    assert len(sig.reversals) == 1
    assert sig.reversals[0].i0 == 99


def test_reversal_record() -> None:
    """A run is written as a plain record with its fields in order."""
    run = signal.Reversal(
        i0=3,
        i1=5,
        charge=0.2,
        v_start=3.70,
        v_end=3.69,
        span_mV=10.0,
        seconds=60.0,
        at_full_current=True,
        n_records=3,
    )
    record = run.record()
    assert list(record) == [
        "i0",
        "i1",
        "charge",
        "v_start",
        "v_end",
        "span_mV",
        "seconds",
        "at_full_current",
        "n_records",
    ]
    assert record["charge"] == 0.2
    assert record["n_records"] == 3
