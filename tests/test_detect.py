"""Tests of peak detection and the choice of reference cycle in ``ratatosk.detect``."""

# pylint: disable=protected-access,too-many-lines

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from ratatosk import detect
from ratatosk.signal import HalfCycleSignal

if TYPE_CHECKING:
    from collections.abc import Callable


def _settling(
    n: int, settle_at: int, *, early: float = 95.0, late: float = 99.5
) -> dict[int, float]:
    """
    Build a CE series that is ``early`` until ``settle_at`` and ``late`` from then on.

    Parameters
    ----------
    n : int
        Number of cycles, from cycle 1.
    settle_at : int
        First settled cycle.
    early : float
        CE in percent before it.
    late : float
        CE in percent from it on.

    Returns
    -------
    dict[int, float]
        CE by cycle.
    """
    return {c: (late if c >= settle_at else early) for c in range(1, n + 1)}


def test_formation_end_settles() -> None:
    """Formation ends at the first cycle from which the CE stays near its later median for the run, and the reason says so."""
    cycle, reason = detect.formation_end(_settling(30, 4))
    assert cycle == 4
    assert (
        reason
        == "CE within 0.1 points of the later median (99.50%) from here for 3 cycles running"
    )


def test_formation_end_floor() -> None:
    """CE settled before the floor: the floor is returned, and the reason says so."""
    cycle, reason = detect.formation_end(_settling(30, 1), floor=3)
    assert cycle == 3
    assert reason == "CE settled by cycle 1; using the floor of 3"


def test_formation_end_too_few() -> None:
    """With too few cycles carrying a CE there is no answer, and the reason says why."""
    assert detect.formation_end({1: 99.0, 2: 99.0}) == (
        None,
        "only 2 cycles with a coulombic efficiency — too few to say when formation ended",
    )


def test_formation_end_ignores_non_finite() -> None:
    """A missing CE is skipped rather than breaking the run, and no efficiencies at all gives no answer."""
    efficiency = _settling(30, 4)
    efficiency[2] = np.nan
    assert detect.formation_end(efficiency)[0] == 4
    assert detect.formation_end(None)[0] is None


def test_formation_end_never_settles() -> None:
    """A CE that alternates never holds within tolerance of the later median."""
    cycle, reason = detect.formation_end({c: 99.0 + (c % 2) for c in range(1, 12)})
    assert cycle is None
    assert reason.endswith("formation may not have finished inside this record")


def test_formation_end_ceiling() -> None:
    """A CE that settles too late in the record is not taken as the end of formation."""
    cycle, reason = detect.formation_end(_settling(60, 30))
    assert cycle is None
    assert "at or below cycle 15" in reason


def test_formation_end_impossible_median_skipped() -> None:
    """A later median above max_ce_pct is steady but impossible, so the scan keeps looking."""
    efficiency = dict.fromkeys(range(1, 30), 110.0)
    assert detect.formation_end(efficiency)[0] is None
    assert (
        detect.formation_end(efficiency, max_ce_pct=120.0)[0]
        == detect.REFERENCE_CYCLE_FLOOR
    )


def test_formation_end_options() -> None:
    """The tolerance, run length and minimum number of later cycles can each be set."""
    efficiency = _settling(30, 4, late=99.5) | {4: 99.3}
    assert detect.formation_end(efficiency)[0] == 5
    assert detect.formation_end(efficiency, tolerance_pp=0.5)[0] == 4
    assert detect.formation_end(efficiency, run=1)[0] == 5
    flat = dict.fromkeys(range(1, 8), 99.5)
    assert detect.formation_end(flat, min_later=10)[0] is None


def test_local_noise_white_noise() -> None:
    """On white noise the estimate recovers the standard deviation."""
    noise = np.random.default_rng(4).normal(0.0, 2.0, 20_000)
    assert detect.local_noise(noise) == pytest.approx(2.0, rel=0.05)


def test_local_noise_blind_to_smooth_curve() -> None:
    """A smooth peak has curvature but no scatter."""
    x = np.linspace(-1.0, 1.0, 400)
    assert detect.local_noise(np.exp(-0.5 * (x / 0.3) ** 2)) < 1e-4


def test_local_noise_is_local() -> None:
    """Around a quiet region the estimate is that region's, not the whole curve's."""
    rng = np.random.default_rng(5)
    curve = np.concatenate([rng.normal(0.0, 0.1, 200), rng.normal(0.0, 5.0, 200)])
    assert detect.local_noise(curve, index=100) < 0.2
    assert detect.local_noise(curve, index=300) > 4.0
    assert detect.local_noise(curve, index=100, half=200) > 1.0


def test_local_noise_window_too_small_uses_whole_curve() -> None:
    """A window too small to measure noise in falls back to the noise of the whole curve."""
    curve = np.random.default_rng(6).normal(0.0, 1.0, 50)
    assert detect.local_noise(curve, index=0, half=2) == detect.local_noise(curve)


def test_local_noise_too_short() -> None:
    """A curve too short to measure noise on gives NaN."""
    assert np.isnan(detect.local_noise(np.ones(6)))


@pytest.mark.parametrize(
    ("span_mv", "voltage", "expected"),
    [
        pytest.param(10.0, np.linspace(3.0, 4.0, 1001), 10, id="1 mV grid"),
        pytest.param(10.0, np.linspace(4.0, 3.0, 1001), 10, id="falling grid"),
        pytest.param(0.1, np.linspace(3.0, 4.0, 1001), 1, id="at least one"),
        pytest.param(10.0, [3.0], 1, id="single point"),
        pytest.param(10.0, [3.0, 3.0, 3.0], 1, id="no spacing"),
    ],
)
def test_voltage_to_samples(
    span_mv: float, voltage: list[float], expected: int
) -> None:
    """A span in mV converts to a whole number of samples on the curve's grid, at least one, whichever way it runs."""
    assert detect._voltage_to_samples(span_mv, voltage) == expected


def _gaussians(voltage: np.ndarray, *peaks: tuple[float, float, float]) -> np.ndarray:
    """
    Sum Gaussian peaks on a voltage grid.

    Parameters
    ----------
    voltage : np.ndarray
        The grid, in volts.
    *peaks : tuple[float, float, float]
        Centre (V), height and sigma (V) of each peak.

    Returns
    -------
    np.ndarray
        The curve.
    """
    curve = np.zeros_like(voltage)
    for centre, height, sigma in peaks:
        curve += height * np.exp(-0.5 * ((voltage - centre) / sigma) ** 2)
    return curve


def _peak_table(*rows: dict[str, float | bool]) -> pd.DataFrame:
    """
    Build a peak table with the columns detection produces.

    Parameters
    ----------
    *rows : dict[str, float | bool]
        Values for each row; missing columns default to a primary peak of zero size.

    Returns
    -------
    pd.DataFrame
        The table, numbered from 1.
    """
    base = {
        "voltage": 0.0,
        "height": 0.0,
        "prominence": 0.0,
        "is_shoulder": False,
        "peak_index": 0,
    }
    table = pd.DataFrame([base | row for row in rows])
    table["peak_id"] = range(1, len(table) + 1)
    return table


VOLTAGE = np.linspace(3.0, 4.0, 1001)


def test_ensure_curve_maximum_adds_missing_peak() -> None:
    """
    The curve's highest point is added as a peak when detection missed it.

    It is measured like any other peak and appended in the order found, so deduplication renumbers it later.
    """
    signal = _gaussians(VOLTAGE, (3.5, 10.0, 0.02), (3.8, 2.0, 0.02))
    peaks = _peak_table(
        {"voltage": 3.8, "height": 2.0, "prominence": 2.0, "peak_index": 800}
    )
    out = detect._ensure_curve_maximum(peaks, VOLTAGE, signal, min_distance_mV=30.0)
    assert out is not None
    assert out["voltage"].tolist() == pytest.approx([3.5, 3.8])
    # Numbered in the order found, before sorting by voltage; deduplication renumbers.
    assert out["peak_id"].tolist() == [2, 1]
    added = out.iloc[0]
    assert added["peak_index"] == 500
    assert added["prominence"] == pytest.approx(10.0, rel=1e-3)
    assert not added["is_shoulder"]


def test_ensure_curve_maximum_into_empty_table() -> None:
    """With no peaks at all, the curve's maximum becomes the only one."""
    signal = _gaussians(VOLTAGE, (3.5, 10.0, 0.02))
    out = detect._ensure_curve_maximum(
        pd.DataFrame(), VOLTAGE, signal, min_distance_mV=30.0
    )
    assert out is not None
    assert len(out) == 1
    assert out.loc[0, "voltage"] == pytest.approx(3.5)
    assert (
        detect._ensure_curve_maximum(None, VOLTAGE, signal, min_distance_mV=30.0)
        is not None
    )


def test_ensure_curve_maximum_already_present() -> None:
    """A maximum already found, within the minimum separation, leaves the table as it is."""
    signal = _gaussians(VOLTAGE, (3.5, 10.0, 0.02))
    peaks = _peak_table(
        {"voltage": 3.51, "height": 9.0, "prominence": 9.0, "peak_index": 510}
    )
    assert (
        detect._ensure_curve_maximum(peaks, VOLTAGE, signal, min_distance_mV=30.0)
        is peaks
    )


def test_ensure_curve_maximum_corrects_shoulder() -> None:
    """A shoulder standing for the maximum is moved onto it and relabelled primary."""
    signal = _gaussians(VOLTAGE, (3.5, 10.0, 0.02))
    peaks = _peak_table(
        {
            "voltage": 3.497,
            "height": 3.0,
            "prominence": 0.0,
            "is_shoulder": True,
            "peak_index": 497,
        }
    )
    peaks["prominence_estimated"] = True
    out = detect._ensure_curve_maximum(peaks, VOLTAGE, signal, min_distance_mV=30.0)
    assert out is not None
    row = out.iloc[0]
    assert row["voltage"] == pytest.approx(3.5)
    assert row["peak_index"] == 500
    assert not row["is_shoulder"]
    assert not row["prominence_estimated"]
    assert peaks.loc[0, "is_shoulder"]


@pytest.mark.parametrize(
    "signal",
    [
        pytest.param(np.linspace(0.0, 1.0, 1001), id="maximum at edge"),
        pytest.param(np.full(1001, np.nan), id="all NaN"),
        pytest.param(np.ones(2), id="too short"),
        pytest.param(None, id="no signal"),
    ],
)
def test_ensure_curve_maximum_unchanged(signal: np.ndarray | None) -> None:
    """A maximum at the edge of the curve, or no usable curve, adds nothing."""
    peaks = _peak_table({"voltage": 3.2})
    assert (
        detect._ensure_curve_maximum(peaks, VOLTAGE, signal, min_distance_mV=30.0)
        is peaks
    )


def test_deduplicate_peaks_keeps_more_prominent() -> None:
    """Of two peaks closer than the minimum separation, the more prominent one stays, and the rest are renumbered."""
    peaks = _peak_table(
        {"voltage": 3.51, "prominence": 5.0, "is_shoulder": True},
        {"voltage": 3.50, "prominence": 9.0},
        {"voltage": 3.80, "prominence": 1.0},
    )
    out = detect._deduplicate_peaks(peaks)
    assert out["voltage"].tolist() == pytest.approx([3.50, 3.80])
    assert out["peak_id"].tolist() == [1, 2]


def test_deduplicate_peaks_later_more_prominent() -> None:
    """When the higher-voltage peak of a pair is the more prominent, the lower one goes."""
    peaks = _peak_table(
        {"voltage": 3.50, "prominence": 1.0}, {"voltage": 3.51, "prominence": 9.0}
    )
    assert detect._deduplicate_peaks(peaks)["voltage"].tolist() == pytest.approx([3.51])


def test_deduplicate_peaks_primary_separation() -> None:
    """Two primaries are held to the primary rule, wider or narrower than the shoulder rule."""
    pair = _peak_table(
        {"voltage": 3.500, "prominence": 9.0}, {"voltage": 3.524, "prominence": 1.0}
    )
    assert len(detect._deduplicate_peaks(pair)) == 2
    assert len(detect._deduplicate_peaks(pair, primary_min_separation_mV=30)) == 1
    doublet = _peak_table(
        {"voltage": 3.500, "prominence": 9.0}, {"voltage": 3.506, "prominence": 7.0}
    )
    assert len(detect._deduplicate_peaks(doublet)) == 1
    assert len(detect._deduplicate_peaks(doublet, primary_min_separation_mV=3)) == 2


def test_deduplicate_peaks_shoulder_keeps_narrow_rule() -> None:
    """A shoulder is only merged with a primary closer than the narrow shoulder separation, not the primary one."""
    peaks = _peak_table(
        {"voltage": 3.500, "prominence": 9.0},
        {"voltage": 3.524, "prominence": 1.0, "is_shoulder": True},
    )
    assert len(detect._deduplicate_peaks(peaks, primary_min_separation_mV=30)) == 2


def test_deduplicate_peaks_without_shoulder_column() -> None:
    """A table without the shoulder column is deduplicated as if nothing were a shoulder."""
    peaks = _peak_table(
        {"voltage": 3.500, "prominence": 9.0}, {"voltage": 3.524, "prominence": 1.0}
    )
    peaks = peaks.drop(columns="is_shoulder")
    assert len(detect._deduplicate_peaks(peaks, primary_min_separation_mV=30)) == 2


def test_deduplicate_peaks_scans_past_near_shoulder() -> None:
    """A primary pair beyond a nearer shoulder is still compared."""
    peaks = _peak_table(
        {"voltage": 3.500, "prominence": 9.0},
        {"voltage": 3.525, "prominence": 1.0, "is_shoulder": True},
        {"voltage": 3.528, "prominence": 2.0},
    )
    out = detect._deduplicate_peaks(peaks, primary_min_separation_mV=40)
    assert out["voltage"].tolist() == pytest.approx([3.500, 3.525])


def test_deduplicate_peaks_small_tables() -> None:
    """A table of one peak, or none, is returned as it is."""
    single = _peak_table({"voltage": 3.5})
    assert detect._deduplicate_peaks(single) is single
    empty = pd.DataFrame()
    assert detect._deduplicate_peaks(empty) is empty


@pytest.mark.parametrize(
    ("centre_v", "left_v", "right_v", "expected"),
    [
        pytest.param(3.5, 3.45, 3.55, (False, False), id="inside"),
        pytest.param(3.99, 3.98, 3.999, (True, False), id="upper clipped, usable"),
        pytest.param(
            3.99, 3.80, 3.999, (False, True), id="upper clipped, mostly missing"
        ),
        pytest.param(3.01, 3.001, 3.02, (True, False), id="lower clipped, usable"),
        pytest.param(
            3.01, 3.001, 3.20, (False, True), id="lower clipped, mostly missing"
        ),
        pytest.param(3.5, 3.001, 3.999, (True, False), id="both clipped"),
        pytest.param(3.999, 3.999, 3.9995, (False, True), id="no reference half-width"),
    ],
)
def test_assess_truncation(
    centre_v: float, left_v: float, right_v: float, expected: tuple[bool, bool]
) -> None:
    """
    A peak at the edge of the window is truncated: usable when enough of it is inside, missing when most of it is not.

    Without a reference half-width it cannot be judged usable.
    """
    assert (
        detect._assess_truncation(centre_v, left_v, right_v, 3.0, 4.0, 0.6) == expected
    )


def test_assess_truncation_edge_tolerance() -> None:
    """The distance from the edge that counts as touching it can be set."""
    assert detect._assess_truncation(3.5, 3.45, 3.97, 3.0, 4.0, 0.6) == (False, False)
    assert detect._assess_truncation(
        3.5, 3.45, 3.97, 3.0, 4.0, 0.6, edge_tol_v=0.05
    ) == (True, False)


def test_shoulder_sigma_gaussian() -> None:
    """The inflection points of a Gaussian sit one sigma either side of the centre."""
    samples = np.arange(201, dtype=float)
    neg_d2 = -np.gradient(np.gradient(np.exp(-0.5 * ((samples - 100) / 12.0) ** 2)))
    assert detect._shoulder_sigma(neg_d2, 100) == pytest.approx(12.0, abs=1.0)


@pytest.mark.parametrize(
    ("neg_d2", "i"),
    [
        pytest.param([1.0, 1.0, 1.0, -1.0], 1, id="runs off the left"),
        pytest.param([-1.0, 1.0, 1.0, 1.0], 1, id="runs off the right"),
        pytest.param([-1.0, 1.0, -1.0], 0, id="at the start"),
        pytest.param([-1.0, 1.0, -1.0], 2, id="at the end"),
        pytest.param([-1.0, -1.0, -1.0], 1, id="no lobe"),
    ],
)
def test_shoulder_sigma_unmeasurable(neg_d2: list[float], i: int) -> None:
    """A shoulder whose curvature lobe runs off the curve, or has no lobe, has no measurable width."""
    assert np.isnan(detect._shoulder_sigma(neg_d2, i))


def test_shoulder_sigma_single_sample_lobe() -> None:
    """A one-sample lobe gives the smallest width."""
    assert detect._shoulder_sigma([-1.0, 1.0, -1.0], 1) == 1.0


@pytest.mark.parametrize(
    ("sigma", "expected"),
    [
        pytest.param(15.0, 19, id="half the FWHM, made odd"),
        pytest.param(3.0, detect.SHOULDER_D2_WINDOW_MIN, id="clamped below"),
        pytest.param(60.0, detect.SHOULDER_D2_WINDOW_MAX, id="clamped above"),
    ],
)
def test_d2_window_from_width(sigma: float, expected: int) -> None:
    """The second-derivative window is half the narrowest peak's FWHM, made odd and kept within its limits."""
    samples = np.arange(1001, dtype=float)
    signal = np.exp(-0.5 * ((samples - 500) / sigma) ** 2)
    assert detect._d2_window(signal, [500], samples.size) == expected


@pytest.mark.parametrize(
    ("peak_indices", "n", "expected"),
    [
        pytest.param([], 1000, 21, id="no peaks, long curve"),
        pytest.param([], 70, 15, id="no peaks, n // 5 made odd"),
        pytest.param([], 20, 11, id="no peaks, short curve"),
        pytest.param([5000], 1000, 21, id="index out of range"),
        pytest.param(["x"], 1000, 21, id="index not a number"),
    ],
)
def test_d2_window_fallback(peak_indices: list[Any], n: int, expected: int) -> None:
    """Without a usable peak the window falls back to a fifth of the curve, made odd, within its limits."""
    signal = np.exp(-0.5 * ((np.arange(1001.0) - 500) / 15.0) ** 2)
    assert detect._d2_window(signal, peak_indices, n) == expected


FLANK_VOLTAGE = np.linspace(3.0, 4.0, 501)


def test_flank_shoulders_finds_shoulder() -> None:
    """A small peak on the flank of a large one is a shoulder, with a measured width."""
    signal = _gaussians(FLANK_VOLTAGE, (3.5, 10.0, 0.04), (3.6, 3.0, 0.02))
    out = detect._flank_shoulders(FLANK_VOLTAGE, signal, [250])
    assert len(out) == 1
    index, sigma = out[0]
    assert FLANK_VOLTAGE[index] == pytest.approx(3.6, abs=0.01)
    assert sigma * 0.002 == pytest.approx(0.02, rel=0.5)


def test_flank_shoulders_not_in_valley() -> None:
    """The trough between two primaries is not a shoulder."""
    signal = _gaussians(FLANK_VOLTAGE, (3.4, 10.0, 0.03), (3.6, 10.0, 0.03))
    assert not detect._flank_shoulders(FLANK_VOLTAGE, signal, [200, 300])


def test_flank_shoulders_gates() -> None:
    """A flank shoulder must be tall enough, inside the voltage limits, and curved enough to count."""
    signal = _gaussians(FLANK_VOLTAGE, (3.5, 10.0, 0.04), (3.6, 3.0, 0.02))
    assert not detect._flank_shoulders(
        FLANK_VOLTAGE, signal, [250], height_fraction=0.9
    )
    assert not detect._flank_shoulders(FLANK_VOLTAGE, signal, [250], v_max_edge=3.55)
    assert not detect._flank_shoulders(FLANK_VOLTAGE, signal, [250], v_min_edge=3.65)
    assert not detect._flank_shoulders(
        FLANK_VOLTAGE, signal, [250], d2_prominence_fraction=2.0
    )


def test_flank_shoulders_parent_not_a_feature() -> None:
    """A barely-rising parent on a curve with a much larger feature elsewhere gets no shoulders."""
    signal = _gaussians(
        FLANK_VOLTAGE, (3.2, 100.0, 0.02), (3.7, 1.0, 0.04), (3.8, 0.3, 0.02)
    )
    peaks = [100, 350]
    assert all(
        FLANK_VOLTAGE[i] < 3.5
        for i, _ in detect._flank_shoulders(FLANK_VOLTAGE, signal, peaks)
    )
    found = detect._flank_shoulders(FLANK_VOLTAGE, signal, peaks, parent_share_min=0.0)
    assert any(FLANK_VOLTAGE[i] == pytest.approx(3.8, abs=0.01) for i, _ in found)


@pytest.mark.parametrize(
    ("voltage", "peaks"),
    [
        pytest.param(np.linspace(3.0, 4.0, 19), [9], id="too short"),
        pytest.param(FLANK_VOLTAGE, [], id="no primaries"),
    ],
)
def test_flank_shoulders_none(voltage: np.ndarray, peaks: list[int]) -> None:
    """A curve too short, or without primary peaks, has no flank shoulders."""
    signal = _gaussians(voltage, (3.5, 10.0, 0.1))
    assert not detect._flank_shoulders(voltage, signal, peaks)


def test_flank_shoulders_smoothing_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A second derivative that cannot be taken yields no shoulders rather than an error."""

    def _refuse(*_args: object, **_kwargs: object) -> np.ndarray:
        """
        Refuse to smooth, as savgol_filter does for a window longer than the curve.

        Parameters
        ----------
        *_args : object
            Ignored.
        **_kwargs : object
            Ignored.

        Returns
        -------
        np.ndarray
            Never returns.

        Raises
        ------
        ValueError
            Always.
        """
        message = "window_length must be less than or equal to the size of x"
        raise ValueError(message)

    monkeypatch.setattr(detect, "savgol_filter", _refuse)
    signal = _gaussians(FLANK_VOLTAGE, (3.5, 10.0, 0.04), (3.6, 3.0, 0.02))
    assert not detect._flank_shoulders(FLANK_VOLTAGE, signal, [250])


PEAK_COLUMNS = [
    "peak_id",
    "voltage",
    "height",
    "height_original",
    "prominence",
    "prominence_estimated",
    "width_V",
    "left_voltage",
    "right_voltage",
    "peak_index",
    "is_shoulder",
    "is_truncated",
    "peaks_capped",
]


def test_detect_peaks_single_two_peaks() -> None:
    """Two separate peaks are found at their centres and widths, numbered in voltage order, with no flags set."""
    dqdv = _gaussians(FLANK_VOLTAGE, (3.3, 10.0, 0.03), (3.7, 5.0, 0.03))
    peaks = detect.detect_peaks_single(FLANK_VOLTAGE, dqdv)
    assert list(peaks.columns) == PEAK_COLUMNS
    assert peaks["voltage"].tolist() == pytest.approx([3.3, 3.7])
    assert peaks["peak_id"].tolist() == [1, 2]
    assert peaks["width_V"].tolist() == pytest.approx([2.3548 * 0.03] * 2, rel=0.05)
    assert not peaks["is_shoulder"].any()
    assert not peaks["is_truncated"].any()
    assert not peaks["prominence_estimated"].any()
    assert not peaks["peaks_capped"].any()


def test_detect_peaks_single_orientation() -> None:
    """A negative lobe is found by its own area, with height of the oriented curve and the original sign kept."""
    dqdv = -_gaussians(FLANK_VOLTAGE, (3.5, 10.0, 0.03))
    peaks = detect.detect_peaks_single(FLANK_VOLTAGE, dqdv)
    assert peaks["height"].tolist() == pytest.approx([10.0], rel=1e-3)
    assert peaks["height_original"].tolist() == pytest.approx([-10.0], rel=1e-3)
    # Told to take the lobe as it is, there is no maximum to find.
    assert detect.detect_peaks_single(FLANK_VOLTAGE, dqdv, orientation=1.0).empty


def test_detect_peaks_single_shoulder() -> None:
    """
    A shoulder on a larger peak's flank is found from the second derivative and flagged as one.

    Its prominence is an estimate and its width is measured; with shoulder detection off it is not reported.
    """
    dqdv = _gaussians(FLANK_VOLTAGE, (3.5, 10.0, 0.04), (3.6, 3.0, 0.02))
    peaks = detect.detect_peaks_single(FLANK_VOLTAGE, dqdv)
    shoulders = peaks[peaks["is_shoulder"]]
    assert shoulders["voltage"].tolist() == pytest.approx([3.6], abs=0.01)
    assert shoulders["prominence_estimated"].all()
    assert (shoulders["width_V"] > 0).all()
    assert not detect.detect_peaks_single(
        FLANK_VOLTAGE, dqdv, shoulder_detection=False
    )["is_shoulder"].any()


def test_detect_peaks_single_truncated() -> None:
    """
    A peak whose half-maximum falls within the edge tolerance of the window is kept and flagged.

    The half-maximum is measured from the peak's prominence base, which on a clipped flank is the window's last
    sample, so a flank reaches the edge only for a peak sitting right against it.
    """
    dqdv = _gaussians(FLANK_VOLTAGE, (3.996, 10.0, 0.006), (3.4, 10.0, 0.03))
    peaks = detect.detect_peaks_single(FLANK_VOLTAGE, dqdv)
    assert peaks["is_truncated"].tolist() == [False, True]


def test_detect_peaks_single_nan_safe() -> None:
    """A missing point in the curve does not stop the peaks around it being found."""
    dqdv = _gaussians(FLANK_VOLTAGE, (3.3, 10.0, 0.03), (3.7, 5.0, 0.03))
    dqdv[10] = np.nan
    assert detect.detect_peaks_single(FLANK_VOLTAGE, dqdv)[
        "voltage"
    ].tolist() == pytest.approx([3.3, 3.7])


def test_detect_peaks_single_rescues_curve_maximum() -> None:
    """A maximum too narrow for the width gate is still a peak."""
    dqdv = _gaussians(FLANK_VOLTAGE, (3.5, 10.0, 0.002))
    peaks = detect.detect_peaks_single(
        FLANK_VOLTAGE, dqdv, min_width_mV=50, local_prominence=False
    )
    assert peaks["voltage"].tolist() == pytest.approx([3.5])


def test_detect_peaks_single_capped() -> None:
    """No more than the maximum number of peaks is reported, the most prominent kept and flagged as capped."""
    centres = [3.05 + 0.06 * k for k in range(15)]
    dqdv = _gaussians(
        FLANK_VOLTAGE, *[(c, 5.0 + k, 0.01) for k, c in enumerate(centres)]
    )
    peaks = detect.detect_peaks_single(FLANK_VOLTAGE, dqdv)
    assert len(peaks) == detect.MAX_PEAKS_PER_HALF_CYCLE
    assert peaks["peaks_capped"].all()
    assert peaks["peak_id"].tolist() == list(
        range(1, detect.MAX_PEAKS_PER_HALF_CYCLE + 1)
    )
    assert peaks["voltage"].is_monotonic_increasing


def test_detect_peaks_single_noise_floor() -> None:
    """A small bump no taller than the local noise is not a peak; the tallest feature always is."""
    rng = np.random.default_rng(7)
    dqdv = _gaussians(FLANK_VOLTAGE, (3.3, 100.0, 0.03), (3.7, 1.5, 0.01))
    dqdv[300:] += rng.normal(0.0, 0.5, FLANK_VOLTAGE.size - 300)
    peaks = detect.detect_peaks_single(
        FLANK_VOLTAGE, dqdv, local_prominence=False, shoulder_detection=False
    )
    assert peaks["voltage"].tolist() == pytest.approx([3.3])


@pytest.mark.parametrize(
    ("voltage", "dqdv"),
    [
        pytest.param(np.linspace(3.0, 4.0, 9), np.ones(9), id="too short"),
        pytest.param(FLANK_VOLTAGE, np.ones(FLANK_VOLTAGE.size), id="flat"),
    ],
)
def test_detect_peaks_single_empty(voltage: np.ndarray, dqdv: np.ndarray) -> None:
    """A curve too short or flat has no peaks."""
    assert detect.detect_peaks_single(voltage, dqdv).empty


def test_detect_peaks_single_all_nan() -> None:
    """A curve of only NaN has no peaks."""
    dqdv = np.full(FLANK_VOLTAGE.size, np.nan)
    with pytest.warns(RuntimeWarning, match="All-NaN slice"):
        assert detect.detect_peaks_single(FLANK_VOLTAGE, dqdv).empty


def test_detect_spec_defaults_and_coercion() -> None:
    """A specification fills in its defaults and stores numbers as floats and switches as booleans."""
    spec = detect.DetectSpec(min_distance_mV=12, shoulder_detection=False)
    assert spec.min_distance_mV == 12.0
    assert isinstance(spec.min_distance_mV, float)
    assert spec.shoulder_detection is False
    assert detect.DetectSpec().replace(shoulder_detection=0).shoulder_detection is False
    assert spec.prominence_fraction == detect.DEFAULT_PROMINENCE_FRACTION
    assert set(spec.as_dict()) == set(detect.DetectSpec.__slots__)


def test_detect_spec_replace() -> None:
    """Replacing a setting makes a new specification, leaves the original alone, and rejects unknown names."""
    spec = detect.DetectSpec()
    changed = spec.replace(min_width_mV=2)
    assert changed.min_width_mV == 2.0
    assert spec.min_width_mV == detect.DEFAULT_MIN_WIDTH_MV
    assert changed.as_dict() | {"min_width_mV": spec.min_width_mV} == spec.as_dict()
    with pytest.raises(TypeError):
        spec.replace(no_such_parameter=1)


def test_detect_spec_repr() -> None:
    """The representation names the settings that matter, in their usual units."""
    assert repr(
        detect.DetectSpec(min_distance_mV=30, truncation_visible_fraction=0.6)
    ) == ("DetectSpec(prom=0.05, dist=30 mV, shoulders=True, visible>=60%)")


def test_detect_spec_matches_detect_peaks_single() -> None:
    """Every parameter is an argument of detect_peaks_single, so a spec can be splatted into it."""
    dqdv = _gaussians(FLANK_VOLTAGE, (3.3, 10.0, 0.03), (3.7, 5.0, 0.03))
    pd.testing.assert_frame_equal(
        detect.detect_peaks_single(
            FLANK_VOLTAGE, dqdv, **detect.DetectSpec().as_dict()
        ),
        detect.detect_peaks_single(FLANK_VOLTAGE, dqdv),
    )


def _detection() -> detect.Detection:
    """
    Build a small detection: three cycles, the reference (cycle 2) with a shoulder on charge and a truncated peak.

    Returns
    -------
    detect.Detection
        The detection.
    """
    one = _peak_table({"voltage": 3.7, "is_truncated": False})
    two = _peak_table({"voltage": 3.7}, {"voltage": 3.8, "is_shoulder": True})
    two["is_truncated"] = [False, True]
    one["is_truncated"] = False
    return detect.Detection(
        name="cell",
        peaks={
            (3, "Charge"): one,
            (1, "Charge"): one,
            (2, "Charge"): two,
            (1, "Discharge"): pd.DataFrame(),
        },
        reference_cycle=2,
        reference_reason="CE settled",
        reference_peaks={"Charge": two},
        spec=detect.DetectSpec(),
        skipped={(4, "Charge"): "too short"},
    )


def test_detection_counts() -> None:
    """The peak count per cycle is reported for each step, and is empty for a step that was not detected."""
    detection = _detection()
    assert detection.counts("Charge").tolist() == [1, 2, 1]
    assert detection.counts("Discharge").tolist() == [0]
    assert detection.counts("Rest").size == 0


def test_detection_reference_voltages() -> None:
    """The reference voltages are those of the reference cycle's peaks for the step."""
    detection = _detection()
    assert detection.reference_voltages("Charge").tolist() == pytest.approx([3.7, 3.8])
    assert detection.reference_voltages("Discharge").size == 0


def test_detection_summary() -> None:
    """The summary names the reference cycle and why, its peaks with their marks, the count per step, and any warnings."""
    lines = _detection().summary().splitlines()
    assert lines[0].split() == ["reference", "cycle", "2"]
    assert lines[1].strip() == "CE settled"
    assert lines[2].endswith("3.700, 3.800*† V")
    assert lines[3].strip().startswith("* shoulder, found on the second derivative; †")
    assert lines[5].endswith("range 1-2, 1 shoulders, 1 truncated")
    assert lines[6].endswith(
        "the reference cycle has 2 charge peak(s) where the median cycle has 1"
    )
    assert lines[10].split()[-1] == "0-0"
    assert lines[11].endswith("1 half-cycle(s)")
    assert lines[12].strip().startswith("edge exclusion ±50 mV")


def test_detection_defaults() -> None:
    """A new detection uses the default reference cycle and has no peaks or specification."""
    detection = detect.Detection(name="empty")
    assert detection.reference_cycle == detect.DEFAULT_REFERENCE_CYCLE
    assert not detection.peaks
    assert detection.spec is None
    assert detection.summary().count("\n") == 1


def _half_cycle(
    dqdv: np.ndarray,
    rebuilt: dict[float, np.ndarray] | None = None,
    *,
    bin_width_mv: float = 2.0,
) -> HalfCycleSignal:
    """
    Build a histogram-path half-cycle whose rebuilds at each phase are given.

    Parameters
    ----------
    dqdv : np.ndarray
        The curve on ``FLANK_VOLTAGE``.
    rebuilt : dict[float, np.ndarray] | None
        The curve rebuilt at each phase; the half-cycle cannot be rebuilt when None.
    bin_width_mv : float
        The bin width used.

    Returns
    -------
    HalfCycleSignal
        The half-cycle.
    """

    def _rebin(frac: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the rebuilt curve at ``frac``.

        Parameters
        ----------
        frac : float
            The phase.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Voltage and dQ/dV.
        """
        assert rebuilt is not None
        return FLANK_VOLTAGE, rebuilt[frac]

    return HalfCycleSignal(
        cycle=1,
        step="Charge",
        direction=1.0,
        voltage=FLANK_VOLTAGE,
        dqdv=dqdv,
        bin_width_mV=bin_width_mv,
        rebin_at_phase=None if rebuilt is None else _rebin,
    )


STABLE = _gaussians(FLANK_VOLTAGE, (3.3, 10.0, 0.03), (3.7, 5.0, 0.03))


def test_phase_stable_keeps_what_stays() -> None:
    """Peaks found again at every phase offset are stable."""
    sig = _half_cycle(STABLE, dict.fromkeys(detect.PHASE_FRACTIONS, STABLE))
    peaks = detect.detect_peaks_single(FLANK_VOLTAGE, STABLE)
    assert detect.phase_stable(sig, peaks, detect.DetectSpec()).tolist() == [True, True]


def test_phase_stable_drops_what_moves() -> None:
    """A candidate that moves 100 mV when the edges move is the binning; the tallest is exempt."""
    moved = _gaussians(FLANK_VOLTAGE, (3.3, 10.0, 0.03), (3.8, 5.0, 0.03))
    rebuilt = dict.fromkeys(detect.PHASE_FRACTIONS, STABLE) | {
        detect.PHASE_FRACTIONS[-1]: moved
    }
    sig = _half_cycle(STABLE, rebuilt)
    peaks = detect.detect_peaks_single(FLANK_VOLTAGE, STABLE)
    assert detect.phase_stable(sig, peaks, detect.DetectSpec()).tolist() == [
        True,
        False,
    ]
    # A wide enough candidate may move further.
    wide = peaks.assign(width_V=0.25)
    assert detect.phase_stable(sig, wide, detect.DetectSpec()).tolist() == [True, True]
    # Only the phases asked for are tried.
    assert detect.phase_stable(
        sig, peaks, detect.DetectSpec(), fractions=[0.2]
    ).tolist() == [True, True]


def test_phase_stable_vanishing_candidate() -> None:
    """A peak that disappears when the bins are shifted is not stable."""
    lone = _gaussians(FLANK_VOLTAGE, (3.3, 10.0, 0.03))
    sig = _half_cycle(STABLE, dict.fromkeys(detect.PHASE_FRACTIONS, lone))
    peaks = detect.detect_peaks_single(FLANK_VOLTAGE, STABLE)
    assert detect.phase_stable(sig, peaks, detect.DetectSpec()).tolist() == [
        True,
        False,
    ]


def test_phase_stable_cannot_judge() -> None:
    """Off the histogram path, without a bin width or with a failed rebuild, everything stays."""
    peaks = detect.detect_peaks_single(FLANK_VOLTAGE, STABLE)
    spec = detect.DetectSpec()
    assert detect.phase_stable(_half_cycle(STABLE), peaks, spec).all()
    nan_width = _half_cycle(STABLE, {}, bin_width_mv=float("nan"))
    assert detect.phase_stable(nan_width, peaks, spec).all()
    short = HalfCycleSignal(
        cycle=1,
        step="Charge",
        direction=1.0,
        bin_width_mV=2.0,
        rebin_at_phase=lambda _frac: (np.linspace(3.0, 4.0, 5), np.ones(5)),
    )
    assert detect.phase_stable(short, peaks, spec).all()
    assert detect.phase_stable(_half_cycle(STABLE, {}), pd.DataFrame(), spec).size == 0


def test_phase_stable_rebuild_fails() -> None:
    """When the curve cannot be rebuilt at another phase, every peak is kept."""

    def _fail(_frac: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Fail to rebuild, as an empty half-cycle does.

        Parameters
        ----------
        _frac : float
            Ignored.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Never returns.

        Raises
        ------
        ValueError
            Always.
        """
        message = "zero-size array to reduction operation"
        raise ValueError(message)

    sig = HalfCycleSignal(
        cycle=1, step="Charge", direction=1.0, bin_width_mV=2.0, rebin_at_phase=_fail
    )
    peaks = detect.detect_peaks_single(FLANK_VOLTAGE, STABLE)
    assert detect.phase_stable(sig, peaks, detect.DetectSpec()).all()


def test_detect_half_cycle() -> None:
    """A half-cycle's peaks are those that survive the phase test, renumbered, and the number dropped is recorded."""
    moved = _gaussians(FLANK_VOLTAGE, (3.3, 10.0, 0.03), (3.8, 5.0, 0.03))
    sig = _half_cycle(STABLE, dict.fromkeys(detect.PHASE_FRACTIONS, moved))
    peaks = detect.detect_half_cycle(sig)
    assert peaks["voltage"].tolist() == pytest.approx([3.3])
    assert peaks["peak_id"].tolist() == [1]
    assert peaks.attrs["phase_unstable_dropped"] == 1
    stable = detect.detect_half_cycle(_half_cycle(STABLE))
    assert len(stable) == 2
    assert stable.attrs["phase_unstable_dropped"] == 0


def test_detect_half_cycle_no_curve() -> None:
    """A half-cycle without a curve, or with a flat one, has no peaks."""
    assert detect.detect_half_cycle(
        HalfCycleSignal(cycle=1, step="Charge", direction=1.0)
    ).empty
    flat = HalfCycleSignal(
        cycle=1, step="Charge", direction=1.0, voltage=FLANK_VOLTAGE, dqdv=np.ones(501)
    )
    assert detect.detect_half_cycle(flat).empty


CYCLES = list(range(1, 21))


def _bands(unsound: set[int]) -> Callable[[int, str], str]:
    """
    Build an integrity check that fails the given cycles.

    Parameters
    ----------
    unsound : set[int]
        Cycles whose half-cycles are anomalous.

    Returns
    -------
    Callable[[int, str], str]
        The band of a half-cycle.
    """
    return lambda cycle, _step: "ANOMALOUS" if cycle in unsound else "clean"


def test_choose_reference_cycle_no_cycles() -> None:
    """Without any cycles the default is returned and marked bad."""
    assert detect.choose_reference_cycle([], bool) == (
        2,
        "no cycles available",
        detect.REF_BAD,
    )


def test_choose_reference_cycle_unchecked() -> None:
    """
    Without an integrity check the default cycle, or the first cycle after it present, is used with a warning.

    Turning the automatic choice off gives the same warning.
    """
    assert detect.choose_reference_cycle(CYCLES, bool) == (
        2,
        "default (no integrity check available)",
        detect.REF_WARN,
    )
    assert detect.choose_reference_cycle([1, 3, 4], bool) == (
        3,
        "default cycle 2 not present",
        detect.REF_WARN,
    )
    assert detect.choose_reference_cycle([5], bool) == (
        5,
        "default cycle 2 not present",
        detect.REF_WARN,
    )
    assert (
        detect.choose_reference_cycle(
            CYCLES, bool, integrity=_bands(set()), auto=False
        )[2]
        == detect.REF_WARN
    )


def test_choose_reference_cycle_default_sound() -> None:
    """The default cycle is used when it passes the integrity check."""
    assert detect.choose_reference_cycle(CYCLES, bool, integrity=_bands(set())) == (
        2,
        "default, and it passes the integrity check",
        detect.REF_OK,
    )


def test_choose_reference_cycle_first_sound_above() -> None:
    """When the default fails the integrity check, the first cycle above it that passes is used."""
    assert detect.choose_reference_cycle(CYCLES, bool, integrity=_bands({2, 3})) == (
        4,
        "cycle 2 failed the integrity check; 4 is the first at or above it that passes",
        detect.REF_OK,
    )


def test_choose_reference_cycle_formation_end() -> None:
    """The end of formation is the reference, or the first sound cycle after it when it failed the integrity check."""
    efficiency = _settling(30, 5)
    cycle, reason, severity = detect.choose_reference_cycle(
        CYCLES, bool, integrity=_bands(set()), efficiency=efficiency
    )
    assert (cycle, severity) == (5, detect.REF_OK)
    assert reason.startswith("formation ended here — CE within 0.1 points")
    cycle, reason, severity = detect.choose_reference_cycle(
        CYCLES, bool, integrity=_bands({5}), efficiency=efficiency
    )
    assert (cycle, severity) == (6, detect.REF_OK)
    assert reason.startswith("formation ended at cycle 5 (CE within")
    assert reason.endswith(
        "which failed the integrity check; 6 is the first after it that passes"
    )


def test_choose_reference_cycle_settled_before_default() -> None:
    """A CE that settled before the default cycle does not move the reference below it."""
    reason = detect.choose_reference_cycle(
        CYCLES, bool, integrity=_bands(set()), efficiency=_settling(30, 1)
    )[1]
    assert (
        reason
        == "default, and it passes the integrity check; CE settled by cycle 1; using the floor of 2"
    )


def test_choose_reference_cycle_formation_not_measured() -> None:
    """
    When the end of formation cannot be measured, the fallback cycle is used with a warning.

    A record too short to reach it uses its latest sound cycle instead.
    """
    efficiency = {c: 99.0 + (c % 2) for c in CYCLES}
    cycle, reason, severity = detect.choose_reference_cycle(
        CYCLES, bool, integrity=_bands(set()), efficiency=efficiency
    )
    assert (cycle, severity) == (detect.REFERENCE_CYCLE_FALLBACK, detect.REF_WARN)
    assert reason.startswith("formation could not be measured — ")
    assert reason.endswith(
        "fell back to cycle 6 and 6 is the first at or above it that passes"
    )
    cycle, reason, severity = detect.choose_reference_cycle(
        [1, 2, 3, 4], bool, integrity=_bands(set()), efficiency=efficiency
    )
    assert (cycle, severity) == (4, detect.REF_WARN)
    assert reason.endswith(
        "the record does not reach cycle 6, so 4 is the latest sound cycle available"
    )


def test_choose_reference_cycle_below_start() -> None:
    """When no cycle from the default on passes, an earlier one that does is used with a warning."""
    assert detect.choose_reference_cycle(
        CYCLES, bool, integrity=_bands(set(CYCLES) - {1})
    ) == (
        1,
        "no cycle at or above 2 passes the integrity check; fell back to 1",
        detect.REF_WARN,
    )


def test_choose_reference_cycle_nothing_sound() -> None:
    """When no cycle passes the integrity check, the default is used unchecked and marked bad."""
    assert detect.choose_reference_cycle(
        CYCLES, bool, integrity=_bands(set(CYCLES))
    ) == (
        2,
        "NO cycle passes the integrity check — using 2 unchecked (default)",
        detect.REF_BAD,
    )


def test_choose_reference_cycle_judges_existing_half_cycles() -> None:
    """A cycle with only one half-cycle is judged on that one; one with none fails."""

    def integrity(cycle: int, step: str) -> str:
        """
        Fail the discharge of cycle 2.

        Parameters
        ----------
        cycle : int
            The cycle.
        step : str
            The step.

        Returns
        -------
        str
            The band.
        """
        return "anomalous" if (cycle, step) == (2, "Discharge") else "suspect"

    assert detect.choose_reference_cycle(CYCLES, bool, integrity=integrity)[0] == 3
    only_charge = detect.choose_reference_cycle(
        CYCLES,
        bool,
        integrity=integrity,
        exists_step=lambda _cycle, step: step == "Charge",
    )
    assert only_charge[0] == 2
    neither = detect.choose_reference_cycle(
        CYCLES, bool, integrity=integrity, exists_step=lambda cycle, _step: cycle > 5
    )
    assert neither[0] == 6
    assert (
        detect.choose_reference_cycle(
            CYCLES, lambda cycle: cycle > 3, integrity=integrity
        )[0]
        == 4
    )


@pytest.mark.parametrize(
    ("profile", "min_width_mv"),
    [
        pytest.param({"class": "sharp"}, 2.0, id="sharp mapping"),
        pytest.param("sharp", 2.0, id="sharp string"),
        pytest.param("moderate", 5.0, id="moderate"),
        pytest.param({}, 5.0, id="no class is broad"),
        pytest.param("unknown", detect.DEFAULT_MIN_WIDTH_MV, id="unknown class"),
    ],
)
def test_detect_spec_for_profile(
    profile: dict[str, str] | str, min_width_mv: float
) -> None:
    """The minimum peak width follows the profile's sharpness, given as a mapping or a class name."""
    spec = detect.detect_spec_for_profile(profile)
    assert spec.min_width_mV == min_width_mv
    assert spec.min_distance_mV == 30.0


def test_detect_spec_for_profile_overrides() -> None:
    """Settings given explicitly replace the profile's; None leaves the default."""
    spec = detect.detect_spec_for_profile(
        "sharp", min_width_mV=7, min_distance_mV=None, prominence_fraction=0.1
    )
    assert spec.min_width_mV == 7.0
    assert spec.min_distance_mV == 30.0
    assert spec.prominence_fraction == 0.1


def _signals(
    curves: dict[tuple[int, str], np.ndarray],
) -> dict[tuple[int, str], HalfCycleSignal]:
    """
    Wrap curves on ``FLANK_VOLTAGE`` as half-cycles.

    Parameters
    ----------
    curves : dict[tuple[int, str], np.ndarray]
        dQ/dV by ``(cycle, step)``.

    Returns
    -------
    dict[tuple[int, str], HalfCycleSignal]
        The half-cycles.
    """
    return {
        (cycle, step): HalfCycleSignal(
            cycle=cycle, step=step, direction=1.0, voltage=FLANK_VOLTAGE, dqdv=dqdv
        )
        for (cycle, step), dqdv in curves.items()
    }


def _recurring_run(n: int = 10) -> dict[tuple[int, str], HalfCycleSignal]:
    """
    Build a charge run: a main peak always, a 40% feature in 60% of cycles, a 50% one in 30% and a 10% one always.

    Parameters
    ----------
    n : int
        Number of cycles.

    Returns
    -------
    dict[tuple[int, str], HalfCycleSignal]
        The half-cycles, with an empty discharge for cycle 1.
    """
    curves = {}
    for cycle in range(1, n + 1):
        parts = [(3.3, 10.0, 0.02), (3.8, 1.0, 0.01)]
        if cycle <= 0.6 * n:
            parts.append((3.6, 4.0, 0.01))
        if cycle <= 0.3 * n:
            parts.append((3.45, 5.0, 0.01))
        curves[(cycle, "Charge")] = _gaussians(FLANK_VOLTAGE, *parts)
    signals = _signals(curves)
    signals[(1, "Discharge")] = HalfCycleSignal(
        cycle=1, step="Discharge", direction=-1.0
    )
    return signals


def test_recurrent_maxima() -> None:
    """Maxima that recur at the same voltage across half-cycles are found, with how often and how much of the curve they carry."""
    result = detect.recurrent_maxima(_recurring_run())
    assert set(result) == {"Charge"}
    charge = result["Charge"]
    assert charge["declined"] is None
    assert charge["n_half_cycles"] == 10
    assert charge["density"] == pytest.approx(2.9)
    features = charge["features"]
    assert [f["voltage"] for f in features] == pytest.approx([3.3, 3.6])
    assert [f["occupancy"] for f in features] == pytest.approx([1.0, 0.6])
    assert [f["n_cycles"] for f in features] == [10, 6]
    assert features[1]["share"] == pytest.approx(0.4, rel=0.01)


def test_recurrent_maxima_thresholds() -> None:
    """Lower occupancy and share thresholds admit rarer, smaller features; switched off, nothing is measured."""
    run = _recurring_run()
    loose = detect.recurrent_maxima(run, min_occupancy=0.3, min_share=0.05)["Charge"][
        "features"
    ]
    assert [f["voltage"] for f in loose] == pytest.approx([3.3, 3.45, 3.6, 3.8])
    assert not detect.recurrent_maxima(run, enabled=False)


def test_recurrent_maxima_declines_dense_curves() -> None:
    """A curve with too many maxima per half-cycle is declined, and the reason says why."""
    result = detect.recurrent_maxima(_recurring_run(), max_density=2.0)["Charge"]
    assert not result["features"]
    assert result["declined"] == (
        "3 local maxima per half-cycle — this curve's maxima are sampling noise rather than structure, so "
        "recurrence cannot be measured on it"
    )


def test_recurrent_maxima_edge_excluded() -> None:
    """A maximum at the window's end recurs perfectly and is not a feature."""
    curve = _gaussians(FLANK_VOLTAGE, (3.3, 10.0, 0.02), (3.98, 8.0, 0.01))
    signals = _signals({(c, "Charge"): curve for c in range(1, 6)})
    features = detect.recurrent_maxima(signals)["Charge"]["features"]
    assert [f["voltage"] for f in features] == pytest.approx([3.3])
    edge_kept = detect.recurrent_maxima(signals, edge_exclusion_mV=0)["Charge"][
        "features"
    ]
    assert [f["voltage"] for f in edge_kept] == pytest.approx([3.3, 3.98])


def test_recurrent_maxima_close_clusters_merge() -> None:
    """Two clusters settling closer than the tolerance are one feature, the better occupied."""
    centres = [3.300, 3.304, 3.308] * 4
    curves = {
        (c, "Charge"): _gaussians(FLANK_VOLTAGE, (v, 10.0, 0.02))
        for c, v in enumerate(centres, start=1)
    }
    features = detect.recurrent_maxima(
        _signals(curves), tolerance_mV=5.0, min_occupancy=0.1
    )["Charge"]["features"]
    assert len(features) == 1
    assert features[0]["voltage"] == pytest.approx(3.302)
    assert features[0]["occupancy"] == pytest.approx(8 / 12)


def test_recurrent_maxima_nothing_to_measure() -> None:
    """Flat curves, or none, give nothing."""
    flat = _signals({(c, "Charge"): np.zeros(FLANK_VOLTAGE.size) for c in range(1, 4)})
    assert not detect.recurrent_maxima(flat)
    assert not detect.recurrent_maxima({})


Peaks = dict[tuple[int, str], pd.DataFrame]
Signals = dict[tuple[int, str], HalfCycleSignal]


def _seeding_case() -> tuple[Peaks, Signals]:
    """
    Build three charge half-cycles with a recurrent shoulder at 3.6 V detected only in cycle 1.

    Cycle 2 has the feature as a weak maximum the detector missed; cycle 3 has only a much smaller one.

    Returns
    -------
    tuple[Peaks, Signals]
        The peak tables and the half-cycles.
    """
    curves = {
        (1, "Charge"): _gaussians(FLANK_VOLTAGE, (3.3, 10.0, 0.02), (3.6, 4.0, 0.01)),
        (2, "Charge"): _gaussians(FLANK_VOLTAGE, (3.3, 10.0, 0.02), (3.604, 4.0, 0.01)),
        (3, "Charge"): _gaussians(FLANK_VOLTAGE, (3.3, 10.0, 0.02), (3.6, 0.5, 0.01)),
    }
    signals = _signals(curves)
    peaks = {
        (1, "Charge"): _peak_table(
            {"voltage": 3.3, "is_truncated": False},
            {"voltage": 3.6, "is_truncated": False},
        ),
        (2, "Charge"): _peak_table({"voltage": 3.3, "is_truncated": False}),
        (3, "Charge"): _peak_table({"voltage": 3.3, "is_truncated": False}),
        (4, "Charge"): pd.DataFrame(),
    }
    return peaks, signals


RECURRENT: dict[str, detect.Recurrence] = {
    "Charge": {
        "features": [{"voltage": 3.6, "occupancy": 1.0, "share": 0.4, "n_cycles": 3}],
        "density": 2.0,
        "declined": None,
        "n_half_cycles": 3,
    }
}


def test_add_recurrent_seeds() -> None:
    """
    A recurrent feature missing from a half-cycle's peaks is added there as a seed, flagged as recurrent.

    A half-cycle that already has it, or whose curve is too small there, is left alone.
    """
    peaks, signals = _seeding_case()
    assert detect.add_recurrent_seeds(peaks, signals, RECURRENT) == 1
    seeded = peaks[(2, "Charge")]
    assert seeded["voltage"].tolist() == pytest.approx([3.3, 3.604])
    assert seeded["is_recurrent"].tolist() == [False, True]
    assert seeded["peak_id"].tolist() == [1, 2]
    assert seeded.loc[1, "prominence"] == pytest.approx(4.0, rel=0.01)
    assert not seeded.loc[1, "is_shoulder"]
    # Already has it; too small to be it; nothing to seed.
    assert len(peaks[(1, "Charge")]) == 2
    assert len(peaks[(3, "Charge")]) == 1
    assert peaks[(4, "Charge")].empty
    assert peaks[(1, "Charge")]["is_recurrent"].dtype == bool


def test_add_recurrent_seeds_tolerances() -> None:
    """The matching tolerance, share tolerance and minimum separation decide which seeds are added."""
    peaks, signals = _seeding_case()
    assert detect.add_recurrent_seeds(peaks, signals, RECURRENT, tolerance_mV=2.0) == 0
    peaks, signals = _seeding_case()
    assert (
        detect.add_recurrent_seeds(peaks, signals, RECURRENT, share_tolerance=0.1) == 2
    )
    peaks, signals = _seeding_case()
    assert (
        detect.add_recurrent_seeds(peaks, signals, RECURRENT, min_distance_mV=400) == 0
    )


def test_add_recurrent_seeds_skips() -> None:
    """A full table, a missing or short half-cycle, or a curve with no maxima is not seeded."""
    peaks, signals = _seeding_case()
    del signals[(2, "Charge")]
    assert detect.add_recurrent_seeds(peaks, signals, RECURRENT) == 0
    peaks, signals = _seeding_case()
    signals[(2, "Charge")] = HalfCycleSignal(cycle=2, step="Charge", direction=1.0)
    assert detect.add_recurrent_seeds(peaks, signals, RECURRENT) == 0
    peaks, signals = _seeding_case()
    signals[(2, "Charge")] = _signals({(2, "Charge"): np.zeros(FLANK_VOLTAGE.size)})[
        (2, "Charge")
    ]
    assert detect.add_recurrent_seeds(peaks, signals, RECURRENT) == 0
    peaks, signals = _seeding_case()
    full = [
        {"voltage": 3.0 + 0.02 * k, "is_truncated": False}
        for k in range(detect.MAX_PEAKS_PER_HALF_CYCLE)
    ]
    peaks[(2, "Charge")] = _peak_table(*full)
    assert detect.add_recurrent_seeds(peaks, signals, RECURRENT) == 0
    assert detect.add_recurrent_seeds(peaks, signals, {}) == 0


def test_add_recurrent_seeds_fills_missing_flags() -> None:
    """Peaks that were detected, not seeded, read False rather than NaN after the concat."""
    peaks, signals = _seeding_case()
    peaks[(1, "Charge")]["is_recurrent"] = [np.nan, True]
    detect.add_recurrent_seeds(peaks, signals, RECURRENT)
    assert peaks[(1, "Charge")]["is_recurrent"].tolist() == [False, True]


def _gap_case() -> tuple[Peaks, dict[str, pd.DataFrame]]:
    """
    Build four charge cycles where the 3.6 V reference peak drifts and is missed in cycle 3.

    Returns
    -------
    tuple[Peaks, dict[str, pd.DataFrame]]
        The peak tables and the reference peaks.
    """
    reference = _peak_table(
        {"voltage": 3.3, "is_truncated": False},
        {"voltage": 3.6, "is_shoulder": True, "is_truncated": False},
    )
    peaks = {
        (1, "Charge"): _peak_table(
            {"voltage": 3.3, "is_truncated": False},
            {"voltage": 3.60, "is_truncated": False},
        ),
        (2, "Charge"): _peak_table(
            {"voltage": 3.3, "is_truncated": False},
            {"voltage": 3.62, "is_truncated": False},
        ),
        (3, "Charge"): _peak_table({"voltage": 3.3, "is_truncated": False}),
        (4, "Charge"): _peak_table(
            {"voltage": 3.3, "is_truncated": False},
            {"voltage": 3.65, "is_truncated": False},
        ),
        (5, "Charge"): pd.DataFrame(),
    }
    return peaks, {"Charge": reference, "Discharge": pd.DataFrame()}


def test_infer_missing_seeds() -> None:
    """
    A reference peak missing from a half-cycle between cycles that have it is inferred from its neighbour.

    The seed carries the neighbour's cycle and shape, and is flagged as inferred.
    """
    peaks, reference = _gap_case()
    assert detect.infer_missing_seeds(peaks, reference) == (1, 0)
    gap = peaks[(3, "Charge")]
    assert gap["voltage"].tolist() == pytest.approx([3.3, 3.62])
    seed = gap.iloc[1]
    assert seed["is_inferred"]
    assert seed["inferred_from_cycle"] == 2
    assert seed["is_shoulder"]
    assert seed["prominence_estimated"]
    assert gap["is_inferred"].tolist() == [False, True]
    assert gap["is_recurrent"].tolist() == [False, False]
    assert peaks[(5, "Charge")].empty
    assert not peaks[(1, "Charge")]["is_inferred"].any()
    assert np.isnan(peaks[(1, "Charge")]["inferred_from_cycle"]).all()


def test_infer_missing_seeds_window() -> None:
    """A seed outside the half-cycle's own range is refused, and counted."""
    peaks, reference = _gap_case()
    result = detect.infer_missing_seeds(
        peaks, reference, windows={(3, "Charge"): (3.0, 3.5)}
    )
    assert result == detect.InferredSeeds(added=0, refused=1)
    assert len(peaks[(3, "Charge")]) == 1


def test_infer_missing_seeds_one_peak_one_reference() -> None:
    """A detected maximum nearer another reference peak does not answer for this one."""
    reference = _peak_table(
        {"voltage": 3.151, "is_truncated": False},
        {"voltage": 3.207, "is_truncated": False},
    )
    peaks = {
        (1, "Charge"): _peak_table(
            {"voltage": 3.151, "is_truncated": False},
            {"voltage": 3.207, "is_truncated": False},
        ),
        (2, "Charge"): _peak_table({"voltage": 3.204, "is_truncated": False}),
    }
    assert detect.infer_missing_seeds(peaks, {"Charge": reference}).added == 1
    assert peaks[(2, "Charge")]["voltage"].tolist() == pytest.approx([3.151, 3.204])


def test_infer_missing_seeds_nothing_to_do() -> None:
    """
    Switched off, without reference peaks, or for a peak never seen nearby, nothing is inferred.

    A tighter tolerance turns drifted peaks into gaps too.
    """
    peaks, reference = _gap_case()
    assert detect.infer_missing_seeds(peaks, reference, enabled=False) == (0, 0)
    assert "is_inferred" not in peaks[(1, "Charge")].columns
    assert detect.infer_missing_seeds(peaks, {}) == (0, 0)
    # At 1 mV only cycle 1's peak answers for 3.6 V, so the drifted ones are gaps too.
    assert detect.infer_missing_seeds(peaks, reference, tolerance_mV=1.0).added == 3
    never_seen = {"Charge": _peak_table({"voltage": 3.9, "is_truncated": False})}
    peaks, _ = _gap_case()
    assert detect.infer_missing_seeds(peaks, never_seen) == (0, 0)


def test_normalise_flags() -> None:
    """The flag columns become booleans, a missing flag read as unset."""
    table = _peak_table({"voltage": 3.3}, {"voltage": 3.4})
    table["is_inferred"] = [np.nan, True]
    table["is_recurrent"] = [True, np.nan]
    table["is_truncated"] = [np.nan, False]
    detect._normalise_flags(table)
    assert table["is_inferred"].tolist() == [False, True]
    assert table["is_recurrent"].tolist() == [True, False]
    assert table["is_truncated"].tolist() == [False, False]
    assert table["is_shoulder"].dtype == bool


def _run(n: int = 6) -> Signals:
    """
    Build a charge run with peaks at 3.3 and 3.6 V, the second missing in cycle 4, and a too-short cycle 7.

    Parameters
    ----------
    n : int
        Number of full cycles.

    Returns
    -------
    Signals
        The half-cycles.
    """
    curves = {
        (c, "Charge"): _gaussians(
            FLANK_VOLTAGE, (3.3, 10.0, 0.02), (3.6, 0.0 if c == 4 else 6.0, 0.02)
        )
        for c in range(1, n + 1)
    }
    signals = _signals(curves)
    signals[(n + 1, "Charge")] = HalfCycleSignal(
        cycle=n + 1, step="Charge", direction=1.0, note="ended early"
    )
    return signals


def test_detect_all(caplog: pytest.LogCaptureFixture) -> None:
    """
    Every half-cycle is detected, gaps are filled, the reference cycle is chosen and the result is logged.

    A half-cycle that ended early is skipped with its reason.
    """
    detection = detect.detect_all(_run(), name="cell")
    assert detection.name == "cell"
    assert detection.reference_cycle == 2
    assert detection.reference_severity == detect.REF_WARN
    assert detection.skipped == {(7, "Charge"): "ended early"}
    assert detection.counts("Charge").tolist() == [2, 2, 2, 2, 2, 2, 0]
    gap = detection.peaks[(4, "Charge")]
    assert gap["is_inferred"].tolist() == [False, True]
    assert gap.loc[1, "inferred_from_cycle"] == 3
    assert detection.reference_voltages("Charge").tolist() == pytest.approx([3.3, 3.6])
    assert "1 seed(s) inferred from neighbouring cycles" in caplog.text
    assert "[cell] : peak detection" in caplog.text


def test_detect_all_quiet(caplog: pytest.LogCaptureFixture) -> None:
    """With verbose off, nothing is logged."""
    detect.detect_all(_run(), verbose=False)
    assert "peak detection" not in caplog.text


def test_detect_all_chooses_with_integrity() -> None:
    """The integrity check moves the reference off a cycle that failed it."""
    detection = detect.detect_all(_run(), integrity=_bands({2}), verbose=False)
    assert detection.reference_cycle == 3
    assert detection.reference_severity == detect.REF_OK


def test_detect_all_explicit_reference(caplog: pytest.LogCaptureFixture) -> None:
    """An explicit reference cycle is used even when it failed the integrity check, which is marked and logged."""
    detection = detect.detect_all(
        _run(), name="cell", reference_cycle=5, integrity=_bands({5})
    )
    assert (detection.reference_cycle, detection.reference_severity) == (
        5,
        detect.REF_BAD,
    )
    assert "reference cycle 5 is flagged ANOMALOUS" in caplog.text
    empty = detect.detect_all({}, reference_cycle=3, verbose=False)
    assert (
        empty.reference_cycle,
        empty.reference_reason,
        empty.reference_severity,
    ) == (
        3,
        "no cycles available",
        detect.REF_BAD,
    )


def test_detect_all_spec() -> None:
    """Held 400 mV apart, and with no shoulder pass to find it on the flank, the 3.6 V feature is not a peak."""
    spec = detect.DetectSpec(min_distance_mV=400, shoulder_detection=False)
    wide = detect.detect_all(_run(), spec=spec, verbose=False)
    assert wide.counts("Charge").tolist() == [1, 1, 1, 1, 1, 1, 0]
    assert wide.spec is not None
    assert wide.spec.min_distance_mV == 400.0


def _has_charge(_cycle: int, step: str) -> bool:
    """
    Say only charge half-cycles exist.

    Parameters
    ----------
    _cycle : int
        Ignored.
    step : str
        The step.

    Returns
    -------
    bool
        Whether it is a charge.
    """
    return step == "Charge"


@pytest.mark.parametrize(
    ("ref", "unsound", "expected"),
    [
        pytest.param(3, None, (3, "set explicitly", detect.REF_WARN), id="unchecked"),
        pytest.param(
            9,
            None,
            (6, "requested cycle not present; adjusted to 6", detect.REF_WARN),
            id="nearest",
        ),
        pytest.param(
            3,
            set(),
            (3, "set explicitly; it passes the integrity check", detect.REF_OK),
            id="sound",
        ),
        pytest.param(
            3,
            {3},
            (
                3,
                "set explicitly; FLAGGED ANOMALOUS by the integrity check",
                detect.REF_BAD,
            ),
            id="anomalous",
        ),
    ],
)
def test_explicit_reference(
    ref: int, unsound: set[int] | None, expected: tuple[int, str, str]
) -> None:
    """An explicit reference is used as given, moved to the nearest cycle present, and marked by its integrity band."""
    integrity = None if unsound is None else _bands(unsound)
    assert (
        detect._explicit_reference(ref, [1, 2, 3, 6], _has_charge, integrity)
        == expected
    )


def test_explicit_reference_unassessed() -> None:
    """A band outside SOUND_BANDS is said, not accepted; with no half-cycles both are asked."""
    asked: list[tuple[int, str]] = []

    def integrity(cycle: int, step: str) -> str:
        """
        Record the question and answer "unknown".

        Parameters
        ----------
        cycle : int
            The cycle.
        step : str
            The step.

        Returns
        -------
        str
            Always ``"unknown"``.
        """
        asked.append((cycle, step))
        return "unknown"

    result = detect._explicit_reference(2, [2], lambda _c, _s: False, integrity)
    assert result == (
        2,
        "set explicitly; the integrity check could not assess it (unknown, unknown)",
        detect.REF_WARN,
    )
    assert asked == [(2, "Charge"), (2, "Discharge")]


def test_half_cycle_windows() -> None:
    """Each half-cycle's voltage window comes from its curve; a half-cycle without one has none."""
    signals = _run()
    windows = detect._half_cycle_windows(signals)
    assert windows[(1, "Charge")] == (3.0, 4.0)
    assert (7, "Charge") not in windows


def test_log_recurrence(caplog: pytest.LogCaptureFixture) -> None:
    """Each step's recurrent features, or why they were not measured, and the seeds added are logged."""
    declined: detect.Recurrence = {
        "features": [],
        "density": 40.0,
        "declined": "too dense",
        "n_half_cycles": 3,
    }
    detect._log_recurrence("cell", RECURRENT | {"Discharge": declined}, 2)
    assert (
        "recurrence (charge): 3.600 V (100% of cycles, 40% of the curve)" in caplog.text
    )
    assert "recurrence (discharge): not measured — too dense" in caplog.text
    assert "2 recurrent seed(s) added" in caplog.text
