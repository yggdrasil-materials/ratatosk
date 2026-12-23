"""
Turn Q, V, I and t into a dQ/dV curve, and record whether it can be trusted.

Two paths build the curve: the histogram path (`histogram_dqdv`, the default) bins the charge each record carried by
voltage and needs no derivative; the derivative path cleans the cycler's own dQ/dV column by sorting, rebinning,
despiking and smoothing it. `half_cycle_report` runs either on one half-cycle and records what was measured on the way.

Notes
-----
PORTED VERBATIM from 1.8.7 Module 1, extracted programmatically rather than retyped, because 1.9.0 must reproduce
every fitted value bit for bit: `classify_dqdv_profile`, `auto_preprocess_params`, `remove_spikes`, `smooth_dqdv`,
`rebin_dqdv` and `strip_cv_hold`.

NEW, and measurement only — nothing here changes a processed curve: `reversals` inventories every contiguous run where
the potential moves against the applied current (how much charge passed, over what voltage band, at what current), and
`half_cycle_report` assembles that per half-cycle.

Reversals are inventoried rather than judged. dQ/dV < 0 during charge means dV/dt < 0: the potential is moving
backwards while current flows. Three different things do that, and 1.8.x conflated them under one threshold: at a redox
peak, at full current, every cycle (a two-phase plateau); at the voltage limit with the current tapering (a
constant-voltage hold); and away from any peak, at full current, sporadically (charge going elsewhere). Only the third
is a fault. Telling them apart needs the peak list, which lives downstream — so this module measures, records where and
how much, and leaves the classification to `analyse`. On the P3 cells a healthy half-cycle passes 0 mAh/g backwards at
full current away from a peak, and a sick one passes 34-103.
"""

# pylint: disable=too-many-lines

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, TypedDict, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger
from scipy.signal import savgol_filter

from .compat import trapezoid

if TYPE_CHECKING:
    from .classes import Dataset

__all__ = [
    "CV_CURRENT_FRACTION",
    "CV_DV_FRACTION",
    "CV_MIN_POINTS",
    "DQDV_METHOD",
    "DQDV_METHODS",
    "EXCLUDE_CV_HOLD",
    "HISTOGRAM_BIN_BY_PROFILE",
    "HISTOGRAM_SMOOTH_BY_PROFILE",
    "ORIENT_PLATEAU_RECORDS",
    "REBIN_WEIGHTED",
    "TERMINAL_TRIM",
    "TERMINAL_TRIM_BAND_MV",
    "TERMINAL_TRIM_FACTOR",
    "TERMINAL_TRIM_FIXED_MV",
    "TERMINAL_TRIM_MAX_FRACTION",
    "Curve",
    "DqDvProfile",
    "HalfCycleSignal",
    "HistogramInfo",
    "PlateauStructure",
    "PreprocessInfo",
    "PreprocessParams",
    "RebinSensitivity",
    "Reversal",
    "ReversalRecord",
    "apply_terminal_trim",
    "auto_preprocess_params",
    "classify_dqdv_profile",
    "dqdv_sign",
    "half_cycle_report",
    "histogram_bin_for_profile",
    "histogram_dqdv",
    "histogram_smooth_for_profile",
    "orient_dqdv",
    "plateau_structure",
    "preprocess_half_cycle",
    "rebin_dqdv",
    "rebin_sensitivity",
    "remove_spikes",
    "reversals",
    "smooth_dqdv",
    "strip_cv_hold",
    "terminal_trim",
    "voltage_window",
]


# =============================================================================
# PORTED FROM 1.8.7 MODULE 1 — do not edit without a bit-identity regression
# =============================================================================

EXCLUDE_CV_HOLD = True
CV_CURRENT_FRACTION = 0.99  # trailing |I| below this x the step median = hold
CV_DV_FRACTION = 0.10  # fallback: trailing |dV| below this x median
CV_MIN_POINTS = 3  # ignore shorter runs; not worth trimming

# Profile classification thresholds, from 1.8.7 Module 1.
_SHARP_IQR_FRACTION = 0.08  # IQR < 8% of range  -> two-phase plateau
_MODERATE_IQR_FRACTION = 0.20  # IQR < 20% of range -> moderate


DqDvProfile = TypedDict(
    "DqDvProfile",
    {
        "class": str,
        "iqr_fraction": float,
        "plateau_fraction": float,
        "description": str,
    },
)
"""The profile classification returned by `classify_dqdv_profile`."""


def classify_dqdv_profile(df: pd.DataFrame, filename: str = "") -> DqDvProfile:
    """
    Classify the electrochemical profile of a dataset to guide dQ/dV preprocessing.

    Examines the voltage profile shape across representative half-cycles to determine whether the material exhibits
    sharp two-phase behaviour (e.g. LTO, LFP), moderate peaks, or broad solid-solution behaviour (e.g. NMC, NNM layered
    oxides).

    The classification uses the voltage interquartile range (IQR) as a fraction of the total voltage window, averaged
    across the first few stable half-cycles. This approach is robust because:

    1. Two-phase materials spend most of their capacity at a nearly constant voltage (the plateau), so the IQR of
       voltage values within a half-cycle is small — typically <5% of the window.
    2. Solid-solution materials have continuously varying voltage, so the IQR spans a substantial fraction of the
       window — typically 30-50%.
    3. Unlike dQ/dV statistics, this method doesn't suffer from the problem of the "peak" being the bulk of the data
       distribution. The voltage profile is the ground truth that dQ/dV is derived from.

    Cycles 2-5 are used where available, to avoid first-cycle formation effects; a half-cycle with fewer than 20
    voltages or a range under 10 mV is skipped. The profile class is the only decision this function makes and it sets
    the smoothing window, spike removal, rebin width, histogram bin width and kernel, and downstream the baseline degree
    and sigma bounds, so it is always logged.

    Parameters
    ----------
    df : pd.DataFrame
        Raw electrochemical data with ``Voltage``, ``Cycle`` and ``Step`` columns.
    filename : str
        Name of the dataset, used only to label the log message.

    Returns
    -------
    DqDvProfile
        Dictionary with ``class`` (``"sharp"``, ``"moderate"`` or ``"broad"``), ``iqr_fraction`` (mean IQR/range across
        half-cycles), ``plateau_fraction`` (mean fraction of points within +/-20 mV of the median voltage) and
        ``description`` (a human-readable summary). When the columns are missing or no half-cycle can be analysed the
        class is ``"broad"`` and both fractions are NaN.
    """
    required = ["Voltage", "Cycle", "Step"]
    if not all(c in df.columns for c in required):
        logger.debug(
            f"[{filename}] : profile broad, assumed — no Voltage/Cycle/Step column"
        )
        return {
            "class": "broad",
            "iqr_fraction": np.nan,
            "plateau_fraction": np.nan,
            "description": "Missing required columns; using default (broad) profile",
        }

    # --- Analyse representative half-cycles ---
    # Use cycles 2-5 (or whatever is available after cycle 1) to avoid
    # first-cycle formation effects. Examine both charge and discharge.
    cycles = sorted(df["Cycle"].dropna().unique())
    if len(cycles) < 2:
        analysis_cycles = cycles[:1]
    else:
        analysis_cycles = [c for c in cycles if c >= 2][:4]
        if not analysis_cycles:
            analysis_cycles = cycles[1:5]  # fallback

    iqr_fractions = []
    plateau_fractions = []

    for cycle in analysis_cycles:
        df_cycle = df[df["Cycle"] == cycle]
        for step in ["Charge", "Discharge"]:
            df_step = df_cycle[df_cycle["Step"] == step]
            voltages = df_step["Voltage"].dropna()

            if len(voltages) < 20:
                continue

            v_min, v_max = voltages.min(), voltages.max()
            v_range = v_max - v_min

            if v_range < 0.01:  # less than 10 mV range — skip
                continue

            # IQR as fraction of range
            q25, q75 = voltages.quantile(0.25), voltages.quantile(0.75)
            iqr = q75 - q25
            iqr_frac = iqr / v_range
            iqr_fractions.append(iqr_frac)

            # Plateau fraction: what proportion of data points sit
            # within +/-20 mV of the median voltage?
            v_median = voltages.median()
            near_median = (voltages >= v_median - 0.020) & (
                voltages <= v_median + 0.020
            )
            plat_frac = near_median.sum() / len(voltages)
            plateau_fractions.append(plat_frac)

    if not iqr_fractions:
        logger.debug(
            f"[{filename}] : profile broad, assumed — no analysable half-cycles"
        )
        return {
            "class": "broad",
            "iqr_fraction": np.nan,
            "plateau_fraction": np.nan,
            "description": "No analysable half-cycles; using default (broad) profile",
        }

    mean_iqr_frac = float(np.mean(iqr_fractions))
    mean_plat_frac = float(np.mean(plateau_fractions))

    # --- Classify ---
    # Primary criterion: IQR fraction
    # Secondary criterion: plateau fraction (catches edge cases)
    if mean_iqr_frac < _SHARP_IQR_FRACTION or mean_plat_frac > 0.6:
        profile_class = "sharp"
        description = (
            "Sharp two-phase profile. "
            "Typical of LTO, LFP, or other flat-plateau materials. "
            "Spike removal disabled; smoothing window reduced."
        )
    elif mean_iqr_frac < _MODERATE_IQR_FRACTION or mean_plat_frac > 0.35:
        profile_class = "moderate"
        description = (
            "Moderate peak sharpness. "
            "Mixed or moderately defined phase transitions. "
            "Spike threshold raised; smoothing window reduced."
        )
    else:
        profile_class = "broad"
        description = (
            "Broad solid-solution profile. "
            "Typical of layered oxides (NMC, NNM, etc.). "
            "Standard preprocessing applied."
        )

    logger.debug(
        f"\n[{filename}]\n"
        f"profile          : {profile_class}\n"
        f"IQR/range        : {mean_iqr_frac:.3f}\n"
        f"plateau fraction : {mean_plat_frac:.2f}\n"
        f"description      : {description}"
    )
    return {
        "class": profile_class,
        "iqr_fraction": mean_iqr_frac,
        "plateau_fraction": mean_plat_frac,
        "description": description,
    }


class PreprocessParams(TypedDict, total=False):
    """
    The dQ/dV preprocessing parameter set, as built by `auto_preprocess_params`.

    The derivative path reads the Savitzky-Golay, spike-removal and rebin keys; the histogram path reads only
    ``histogram_bin_mV`` and ``histogram_smooth_bins``. ``dqdv_method`` selects the path and is added by the caller.
    """

    smoothing_window: int | None
    polyorder: int
    spike_removal: bool
    spike_window_size: int
    spike_threshold_multiplier: float
    second_smooth_window: int | None
    rebin_width_mV: float | None
    histogram_bin_mV: float | None
    histogram_smooth_bins: int | None
    auto_detected: bool
    profile_class: str
    profile_description: str
    iqr_fraction: float
    plateau_fraction: float
    dqdv_method: str


def auto_preprocess_params(
    profile: Mapping[str, object],
    user_params: Mapping[str, object] | None = None,
) -> PreprocessParams:
    """
    Select preprocessing parameters based on the voltage profile classification.

    Returns a complete set of preprocessing parameters appropriate for the detected profile type. User-supplied values
    other than ``"auto"`` override the auto-selected defaults, allowing fine-tuning without losing the benefit of
    auto-detection.

    Parameter logic by profile class:

    sharp (LTO, LFP)
        Spike removal OFF: the genuine dQ/dV peaks are so extreme relative to the background that any MAD-based
        despiking will treat them as outliers. With dQ/dV values of thousands at the plateau and near-zero elsewhere,
        there is no local context for the rolling window to use. Smoothing window 5: the peaks are very narrow in
        voltage space, so a wide window attenuates the peak height and distorts the shape. Window 5 with polyorder 3
        preserves the peak while removing point-to-point noise.
    moderate
        Spike threshold raised to 6.0 (from default 3.0): protects sharper peaks while still catching genuine noise
        spikes. Smoothing window 9: compromise between peak preservation and noise reduction.
    broad (NMC, NNM)
        Original defaults: window 15, spike threshold 3.0. These were tuned for layered oxide cathodes and work well.

    The histogram path's bin width and smoothing half-width are chosen from the profile class in the same way.

    Parameters
    ----------
    profile : Mapping[str, object]
        Output from `classify_dqdv_profile`; a missing ``class`` is treated as ``"broad"``.
    user_params : Mapping[str, object] | None
        User-supplied parameters. Any of the profile-dependent keys whose value is not ``"auto"`` overrides the
        auto-selected value; other keys are ignored.

    Returns
    -------
    PreprocessParams
        Complete preprocessing parameter set: the Savitzky-Golay, spike-removal and rebin keys, the histogram bin width
        and smoothing, and the metadata ``auto_detected``, ``profile_class``, ``profile_description``,
        ``iqr_fraction`` and ``plateau_fraction``.
    """
    if user_params is None:
        user_params = {}

    profile_class = str(profile.get("class", "broad"))

    # --- Auto-selected defaults by profile class ---
    auto: dict[str, Any]
    if profile_class == "sharp":
        auto = {
            "smoothing_window": 5,
            "polyorder": 3,
            "spike_removal": False,
            "spike_window_size": 5,
            "spike_threshold_multiplier": 10.0,
            "second_smooth_window": 11,
            "rebin_width_mV": 2.0,
        }
    elif profile_class == "moderate":
        auto = {
            "smoothing_window": 9,
            "polyorder": 3,
            "spike_removal": True,
            "spike_window_size": 5,
            "spike_threshold_multiplier": 6.0,
            "second_smooth_window": None,
            "rebin_width_mV": None,
        }
    else:  # broad
        auto = {
            "smoothing_window": 15,
            "polyorder": 3,
            "spike_removal": True,
            "spike_window_size": 5,
            "spike_threshold_multiplier": 3.0,
            "second_smooth_window": None,
            "rebin_width_mV": None,
        }

    # --- Apply user overrides (non-'auto' values take priority) ---
    final: dict[str, Any] = {}
    for key, value in auto.items():
        user_val = user_params.get(key, "auto")
        final[key] = value if user_val == "auto" else user_val

    # The histogram path's one parameter, chosen the same way everything else
    # here is: from the measured profile class.
    final["histogram_bin_mV"] = histogram_bin_for_profile(profile_class)
    final["histogram_smooth_bins"] = histogram_smooth_for_profile(profile_class)

    # --- Metadata ---
    final["auto_detected"] = True
    final["profile_class"] = profile_class
    final["profile_description"] = profile.get("description", "")
    final["iqr_fraction"] = profile.get("iqr_fraction", np.nan)
    final["plateau_fraction"] = profile.get("plateau_fraction", np.nan)

    return cast("PreprocessParams", final)


# --- Preprocessing functions (defined once, used everywhere) ---


def remove_spikes(
    series: pd.Series, window_size: int = 5, threshold_multiplier: float = 3.0
) -> tuple[pd.Series, int]:
    """
    Detect and replace spikes using rolling median and MAD.

    Uses median-based statistics rather than mean/std to prevent the spike
    from contaminating its own detection window — a known failure mode of
    mean-based rolling outlier detection.

    The MAD (median absolute deviation) is scaled by 1.4826 to give a
    consistent estimator of the standard deviation for normally-distributed
    data (Rousseeuw & Croux, 1993).

    Parameters
    ----------
    series : pd.Series
        The dQ/dV values to despike.
    window_size : int
        Rolling window size (should be odd for centred window).
    threshold_multiplier : float
        Number of scaled MADs for spike detection threshold.

    Returns
    -------
    despiked : pd.Series
        Cleaned series with spikes replaced by rolling median.
    n_spikes : int
        Number of spikes detected and replaced.
    """
    rolling_median = series.rolling(
        window=window_size, center=True, min_periods=1
    ).median()

    # MAD scaled to approximate std for normal distributions
    abs_dev = (series - rolling_median).abs()
    rolling_mad = (
        abs_dev.rolling(window=window_size, center=True, min_periods=1).median()
        * 1.4826
    )

    # Floor to prevent division issues in constant regions
    mad_floor = series.abs().max() * 1e-6
    rolling_mad = rolling_mad.clip(lower=mad_floor)

    is_spike = abs_dev > (threshold_multiplier * rolling_mad)
    n_spikes = int(is_spike.sum())

    despiked = series.copy()
    despiked[is_spike] = rolling_median[is_spike]

    return despiked, n_spikes


def smooth_dqdv(
    values: npt.NDArray[np.float64], window_size: int | None, polyorder: int = 3
) -> tuple[npt.NDArray[np.float64], bool]:
    """
    Apply Savitzky-Golay smoothing to dQ/dV data.

    Handles edge cases: None/small window sizes, even windows (auto-corrected to odd), insufficient data points, and
    polyorder >= window_size. If the filter itself fails a warning is logged and the data are returned unsmoothed.

    Parameters
    ----------
    values : npt.NDArray[np.float64]
        The dQ/dV values to smooth.
    window_size : int | None
        Savitzky-Golay window length. If None or <= 1, no smoothing is applied; an even value is increased by one.
    polyorder : int
        Polynomial order for the filter, reduced to ``window_size - 1`` if it is not smaller than the window.

    Returns
    -------
    smoothed : npt.NDArray[np.float64]
        Smoothed values, or a copy of the original if smoothing was not applicable.
    was_smoothed : bool
        Whether smoothing was actually applied.
    """
    if window_size is None or window_size <= 1:
        return values.copy(), False

    # Ensure window_size is odd (Savitzky-Golay requirement)
    if window_size % 2 == 0:
        window_size += 1

    if len(values) <= window_size:
        return values.copy(), False

    polyorder = min(polyorder, window_size - 1)

    try:
        return savgol_filter(values, window_size, polyorder), True
    except (ValueError, np.linalg.LinAlgError) as e:
        logger.warning(
            f"Savitzky-Golay smoothing failed ({e}). Returning unsmoothed data."
        )
        return values.copy(), False


# How a bin's dQ/dV is estimated from the records inside it.
#
# 1.8.7 took the plain MEAN of the per-record dQ/dV values. Each record's
# value is dQi/dVi, so an unweighted mean gives a record spanning 0.1 mV the
# same say as one spanning 3 mV — and on a plateau the 0.1 mV records are
# both the most numerous and the least trustworthy, because their dV is at
# the cycler's resolution limit. The bin's actual charge per volt is
# sum(dQi)/sum(|dVi|), which is the |dV|-WEIGHTED mean of the same values.
#
# Measured on LTO cell A cycle 2 charge, sweeping the bin width 0.5-8 mV:
#
#             integrated area      apex height      notch at the apex
#   mean       73 - 91  (24%)      3422 -> 1752     present at 2 mV
#   weighted   77 - 82  ( 5%)      3909 -> 2739     gone at 2 mV
#
# An area that moves by a quarter when the bin width changes is not a
# measurement of anything, and the notch it leaves at the apex reads as a
# split peak. Set False to restore 1.8.7's mean.
REBIN_WEIGHTED = True


def _record_dv(voltage: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """
    Calculate the voltage span each record stands for, by the mid-point rule.

    Each record is credited with half the gap to each neighbour; the first and last records take only the inward half.

    Parameters
    ----------
    voltage : npt.ArrayLike
        Voltages of the records, in order.

    Returns
    -------
    npt.NDArray[np.float64]
        Absolute voltage span of each record. With fewer than two records every span is 1.
    """
    v = np.asarray(voltage, float)
    if v.size < 2:
        return np.ones_like(v)
    e = np.empty(v.size + 1)
    e[1:-1] = 0.5 * (v[1:] + v[:-1])
    e[0], e[-1] = v[0], v[-1]
    return np.abs(np.diff(e))


# =============================================================================
# THE DERIVATIVE-FREE PATH
# =============================================================================
# Ratatosk's original curve is the CYCLER's own dQ/dV column, cleaned: sorted
# by voltage, rebinned, despiked, smoothed. That column is a numerical
# derivative, and on a flat plateau a numerical derivative is in trouble —
# dV sits in the denominator and goes to zero.
#
# Measured on the LTO triplicate: the cycler's dQ/dV column, integrated over
# its own voltage axis, recovers only 43-68% of the cycler's own delivered
# capacity. The charge is in the file; the derivative loses it.
#
# The alternative needs no derivative at all. If you bin the records by
# voltage and add up the CAPACITY each record carried, the sum in a bin
# divided by the bin width IS dQ/dV over that bin:
#
#         dQ/dV  ~  (sum of dq in the bin) / (bin width)
#
# and by construction the whole curve integrates back to the delivered
# capacity, because every record's charge is counted exactly once. That is
# the point: integral fidelity is 1 by arithmetic rather than by luck.
#
# Flores and Clark (J. Electrochem. Soc. 173, 120520, 2026) give this as a
# histogram of voltage values scaled by total capacity, which is the same
# thing when capacity is sampled at uniform intervals. The dq-weighted form
# implemented here is their recommended correction for the case where it is
# not — a rate step, a sampling change, a constant-voltage hold — and it is
# exact rather than proportional, so it is used unconditionally.
#
# What this method does NOT need, and why that matters:
#
#   * no smoothing, so no smoothing parameters chosen by eye;
#   * no despiking;
#   * no `orient_dqdv`, because a histogram does not care which way the
#     voltage was moving when a record was taken — the non-monotonic plateau
#     that inverts a derivative simply puts its charge in the right bin;
#   * one parameter, the bin width, which means exactly what it says.
#
# Measured on the same LTO half-cycles: integral fidelity 0.994-0.996 at
# every bin width from 0.5 to 5 mV, against 0.62-0.71 for the derivative.

HISTOGRAM_BIN_MV = 1.0
# ...but the right bin width depends on the narrowest feature that has to be
# resolved, exactly as the rebin width already did. A bin should be a small
# fraction of a peak's width: too fine and the histogram is sparse, noisy and
# slow to fit; too coarse and it blurs shoulders together.
#
#   sharp     LTO/LFP, FWHM ~15 mV        1 mV   ~15 bins across the peak
#   moderate                              2 mV
#   broad     layered oxides, FWHM 60+    5 mV   ~12 bins across the peak
#
# Measured: on a broad P3 profile, 1 mV bins over a 2.15 V window are mostly
# empty, and fitting the resulting noise took several times longer than the
# same half-cycle at a sensible width — for no extra information, because the
# features are 30-200 mV wide.
HISTOGRAM_BIN_BY_PROFILE = {"sharp": 1.0, "moderate": 2.0, "broad": 5.0}


def histogram_bin_for_profile(
    profile: Mapping[str, object] | str | None, default: float = HISTOGRAM_BIN_MV
) -> float:
    """
    Look up the histogram bin width for a measured profile class.

    The width should be a small fraction of the narrowest feature to be resolved; see ``HISTOGRAM_BIN_BY_PROFILE``.

    Parameters
    ----------
    profile : Mapping[str, object] | str | None
        A profile from `classify_dqdv_profile` or its ``class`` string.
    default : float
        Width in mV returned for an unknown class.

    Returns
    -------
    float
        Bin width in mV.
    """
    cls = profile.get("class") if isinstance(profile, Mapping) else profile
    return float(HISTOGRAM_BIN_BY_PROFILE.get(str(cls), default))


# Flores and Clark report good smoothness and voltage reconstruction with a
# Gaussian kernel of one — a weighted average of each bin with its immediate
# neighbours. 0 disables it. Anything larger starts reintroducing the
# parameter-chosen-by-eye problem this method exists to avoid.
HISTOGRAM_SMOOTH_KERNEL = 1
# ...and how wide it should be depends on the profile, for the same reason the
# bin width does. A histogram's bin-to-bin scatter is COUNTING noise, and peak
# DETECTION runs on that scatter unless it is damped. On a sharp profile the
# peak towers over the noise and no amount of kernel changes what is found; on
# a broad one the features are shallow and 1 mV of scatter looks like a
# shoulder.
#
# Measured on P3 cell A, half-width in bins against peaks detected per
# half-cycle (the derivative path finds 5, range 4-7):
#
#     1 -> 13     3 -> 12     4 -> 7     6 -> 6     8 -> 6
#
# 6 gives parity with the derivative path. Integral fidelity over that whole
# sweep moves from 0.9403 to 0.9379 — a quarter of a percent, and it is an
# edge effect of the zero-padded convolution, not a loss of counted charge.
# BROAD RAISED 6 -> 16 IN 1.9.0.26, measured on the NNM (P3 NaNiMnO2)
# triplicate — 100 cycles, CE 84-89%, exactly the noisy broad curve this
# entry is for. Detection was finding a different number of peaks almost
# every cycle (discharge sd 1.16 peaks, range 3-9), which is what puts a
# reference peak list out of step with the rest of the run.
#
# The test was not "does the curve look smoother" — it was whether a feature
# PERSISTS. A real redox feature appears in nearly every cycle at the same
# voltage; noise appears sporadically. Clustering every detected peak across
# 100 cycles of NNM cell C:
#
#   smoothing   discharge count sd   persistent (>=80% of cycles)
#      6 (old)        1.16            2.026, 3.153, 3.547
#     12             0.85             2.031, 3.221, 3.547
#     16 (new)       0.61             2.036, 3.221, 3.547
#     20             0.55             2.039, 3.220, 3.547
#
# The persistent set does not change. Every real feature survives to 20 bins,
# the scatter halves by 16, and on CHARGE a third feature at 3.996 V crosses
# into persistence at 16 (86% of cycles) having been below it at 6 — so the
# smoothing finds one more real feature than it loses, which is none.
# 16 rather than 20 because the gain flattens and there is no reason to
# smooth further than the evidence supports.
#
# This CANNOT affect LTO. The value is keyed to the profile class, and the
# classifier separates the two without overlap: LTO measures IQR/range
# 0.019-0.030 with a plateau fraction of 0.64-0.68 and classifies "sharp"
# (kernel 1); NNM measures 0.386-0.444 with a plateau fraction of 0.02-0.09
# and classifies "broad". Verified unchanged on the LTO triplicate.
HISTOGRAM_SMOOTH_BY_PROFILE = {"sharp": 1, "moderate": 3, "broad": 16}


def histogram_smooth_for_profile(
    profile: Mapping[str, object] | str | None, default: int = HISTOGRAM_SMOOTH_KERNEL
) -> int:
    """
    Look up the histogram smoothing half-width for a measured profile class.

    See ``HISTOGRAM_SMOOTH_BY_PROFILE`` for how each value was measured.

    Parameters
    ----------
    profile : Mapping[str, object] | str | None
        A profile from `classify_dqdv_profile` or its ``class`` string.
    default : int
        Half-width in bins returned for an unknown class.

    Returns
    -------
    int
        Binomial kernel half-width in bins.
    """
    cls = profile.get("class") if isinstance(profile, Mapping) else profile
    return int(HISTOGRAM_SMOOTH_BY_PROFILE.get(str(cls), default))


# A bin much narrower than the voltage step between records produces empty
# bins and a sparse, noisy curve. Below this multiple of the median record
# spacing the requested width is widened, and the fact is reported.
HISTOGRAM_MIN_BIN_FACTOR = 1.0

# ...and the MEDIAN is the wrong statistic to widen against, because it
# guarantees that half the curve is under-filled. Records arrive at a fixed
# charge interval (constant current, time-based logging), so their voltage
# spacing is dQ_per_record / (dQ/dV): narrow on a peak, wide on a shelf, by
# the same factor the curve itself varies. Widening to the median leaves the
# low half of the curve with fewer records than bins, the bins there alternate
# between one record and none, and the 16-bin smoothing turns that into a
# ripple at the beat period between the record spacing and the bin width.
#
# Measured, NMC111 cell A cycle 5 charge, the 4.10-4.45 V shelf:
#
#   path / bin            empty bins   mean occupancy   maxima found on shelf
#   derivative (1.8.7)         -             -                    0
#   histogram, 6.3 mV        60/223         0.87                  4
#   histogram, 8 mV          36/175         1.11                  0
#   histogram, 10 mV         24/140         1.39                  0
#   histogram, 20 mV         11/70          2.79                  0
#
# The raw Q(V) across that shelf is a straight line (dQ per record constant to
# 0.45%, dV per record 6.6-7.1 mV), so there is nothing there to resolve. The
# four maxima are the beat, and they are gone the moment the bins can be
# filled. They are also absent from the derivative path, which has no bins to
# beat against — which is how the artefact was first noticed.
#
# Mean occupancy is exactly `n_records * width / span`, so requiring a minimum
# mean occupancy is the same thing as widening to the MEAN record spacing.
# 1.0 is the floor with a name: never return a curve with fewer measurements
# in it than bins. It is not a smoothing parameter and it is not tuned to a
# chemistry -- it is the same statement as `sigma_min` from the bin width and
# `WIDTH_MIN_SAMPLES` from the sampling interval.
# THE BIN WIDTH IS SET FROM AN AVERAGE OVER A CURVE WHOSE RECORD DENSITY
# VARIES A HUNDREDFOLD, AND ON A SHARP PROFILE THE PEAK PAYS FOR THE SHELF.
# Measured in 1.9.0.60; the constant is UNCHANGED, because no value of it
# fixes this and the honest answer is to report the limit.
#
# `w_occ` below asks for one record per bin ON AVERAGE across the window. The
# paragraph under `counts` already explains why that average is not the
# quantity that matters: records arrive at a fixed charge interval, so their
# voltage spacing is dQ_per_record / (dQ/dV) and is widest exactly where the
# curve is lowest. The average is therefore set by the SHELF, and the PEAK is
# binned at the shelf's scale.
#
# LTO cell A cycle 5 charge, 373 records: 220 of them (59%) lie in the 13 mV
# across the peak's half maximum, 0.06 mV apart. The rule asks for 3.49 mV
# bins, 3.26 mV after rounding — fifty times coarser than the records there —
# and 236 of the 373 bins hold nothing at all. The peak is described by five
# bins whose occupancies are 1, 107, 47, 39, 26: the leading flank, which is
# where the asymmetry ratio comes from, is one record.
#
# SWEPT over bin width on the LTO triplicate, 64 half-cycles, same detection
# and same fitter, with this floor disabled so the request is honoured:
#
#     bin mV   FWHM/bins   fitted FWHM   sigma   sigma_r   charge k    R2
#       0.50       9.5         4.56       1.89     1.71       5.5     0.9596
#       1.00       7.0         5.57       2.34     3.35       8.3     0.9841
#       2.00       6.0         7.82       3.77     3.16      12.1     0.9940
#       3.26*      5.0        11.12       4.82     4.86       3.4     0.9972
#       5.00       5.0        14.53       6.17     6.35       1.9     0.9979
#                                                       (* what this rule picks)
#
# THE FITTED FWHM IS 2.9x THE BIN WIDTH AT EVERY WIDTH TESTED, over a factor
# of ten. It is the histogram's width, not the peak's. The asymmetry ratio has
# no stable value either — 1.9 to 12.1 on charge, and within a single width it
# ranges 0.11 to 20.0, which is the bound.
#
# AND R2 RISES MONOTONICALLY AS THE BINS COARSEN, 0.960 to 0.998, which is the
# trap: coarser bins are smoother, so a smooth model fits them better. R2 here
# measures how much the histogram has smoothed the data. It is the third time
# in this project that R2 has moved the opposite way to the answer.
#
# WHY NOT JUST BIN FINER. At 0.5 mV the peak gets 9.5 bins — but the shelf is
# then 99% empty, and empty shelf bins are what the quantisation ripple of
# 1.9.0.56 was made of. There is no width that serves both, because the two
# regions differ by two orders of magnitude in record density. Equal-occupancy
# binning is the obvious non-uniform answer and was measured in 1.9.0.55: it
# was worse, with 143 of 186 LTO bins degenerate.
#
# SO THIS IS A LIMIT OF THE MEASUREMENT, not of the code. The remedy is at the
# cycler — log on dV as well as dt, so records are spread in voltage instead of
# piling up on the plateau — and until then the widths on a sharp profile are
# not measurements and the report says so (`report._lineshape_sentence`).
#
# IT IS CONFINED TO `sharp`. Bins across the fitted FWHM, production build:
# LTO 3.7-3.8 (57-70% flagged `width_undersampled`), NNM 17.0-21.3 (0-1 of
# 3834 flagged), NMC 27.7-31.4 (none). The AREAS are unaffected — integral
# fidelity is 0.994-0.996 at every width from 0.5 to 5 mV — so what is
# withheld is the width and its ratio, not the capacity.
HISTOGRAM_MIN_OCCUPANCY = 1.0

# --- how a record's charge is assigned to a bin ---------------------------
# COUNTING (False) drops the whole of an increment's charge into the bin that
# contains the increment's MIDPOINT voltage. A bin's value is then an integer
# multiple of dq_per_record / width, and where the bins are finer than the
# records that integer is 0 or 1: the curve becomes a telegraph signal and the
# smoothing kernel turns it into a ripple at the beat period between the
# record spacing and the bin width. Measured on NMC111 cell A cycle 5 charge,
# 4.15-4.42 V, at 7.18 mV bins: 108 108 107 107 107 108 108 108 109 111 113
# 116 119 122 -- against a raw Q(V) over that span which is a straight line.
#
# EXACT (True) uses the fact that an increment is not a point. It spans
# [v_i, v_i+1], and the charge that passed inside a bin's edges is the part of
# that span the bin covers. Spreading each increment across the bins it
# actually overlaps is exact charge accounting -- it conserves the total by a
# telescoping sum, it introduces no parameter, and it reduces to the counting
# behaviour whenever an increment lies inside one bin. It is the same thing as
# interpolating Q(V) at the bin edges and differencing, which is what the
# quantity means. The same half-cycle, same bins, exact assignment:
# 110 110 111 111 112 113 113 113 113 113 112 112 112 112.
#
#   NMC111 cell A charge, identical bin width      counting     exact
#     empty bins                                     44           0
#     curvature scatter on the shelf                 0.28%        0.07%
#     maxima detected on the 4.1-4.45 V shelf        2            0
#     components detected in the half-cycle          6            3
#
# Zero-span increments -- a plateau where the recorded voltage does not move,
# which is most of an LTO half-cycle -- carry their whole charge at one
# voltage and go wholly into the bin containing it, as before. That case is
# why the histogram exists and it is not changed here.
HISTOGRAM_EXACT_CHARGE = True


def _charge_in_bins(
    v0: npt.NDArray[np.floating],
    v1: npt.NDArray[np.floating],
    dq: npt.NDArray[np.floating],
    edges: npt.NDArray[np.floating],
) -> npt.NDArray[np.float64]:
    """
    Calculate the charge in each bin, spreading each increment over the span it covers.

    Built as a cumulative: G(e) is the charge that passed below voltage ``e``, so the charge in a bin is a difference of
    two values of G and the total over all bins telescopes to the charge that entered the calculation. An increment
    whose two voltages are equal carries its whole charge at one voltage and goes into the bin containing it.

    Parameters
    ----------
    v0 : npt.NDArray[np.floating]
        Voltage at one side of each increment.
    v1 : npt.NDArray[np.floating]
        Voltage at the other side of each increment; the order of the pair does not matter.
    dq : npt.NDArray[np.floating]
        Charge carried by each increment.
    edges : npt.NDArray[np.floating]
        Monotonically increasing bin edges.

    Returns
    -------
    npt.NDArray[np.float64]
        Charge in each of the ``edges.size - 1`` bins.
    """
    lo = np.minimum(v0, v1)
    hi = np.maximum(v0, v1)
    span = hi - lo
    moving = span > 0
    cumulative = np.zeros(edges.size, dtype=float)

    if np.any(moving):
        lo_moving = lo[moving]
        hi_moving = hi[moving]
        dq_moving = dq[moving]
        # Chunked so a long half-cycle cannot build a huge intermediate.
        chunk = max(1, int(4_000_000 // max(edges.size, 1)))
        for a in range(0, lo_moving.size, chunk):
            b = min(a + chunk, lo_moving.size)
            frac = np.clip(
                (edges[None, :] - lo_moving[a:b, None])
                / (hi_moving[a:b, None] - lo_moving[a:b, None]),
                0.0,
                1.0,
            )
            cumulative += (dq_moving[a:b, None] * frac).sum(axis=0)

    if np.any(~moving):
        # A stationary increment is all at one voltage: it belongs to the bin
        # containing it, and to every cumulative value above that bin.
        k = np.searchsorted(edges, lo[~moving], side="right")
        k = np.clip(k, 1, edges.size - 1)
        add = np.zeros(edges.size, dtype=float)
        np.add.at(add, k, dq[~moving])
        cumulative += np.cumsum(add)

    return np.diff(cumulative)


class HistogramInfo(TypedDict, total=False):
    """
    Diagnostics returned by `histogram_dqdv`; how to tell a good binning from a bad one.

    ``bin_width_mV`` to ``unvisited_mV`` are always present; the occupancy keys and ``dq_per_record`` only once a curve
    has been built.
    """

    bin_width_mV: float
    n_bins: int
    n_empty: int
    charge_in_window: float
    charge_total: float
    widened: bool
    widened_by: str
    unvisited_mV: float
    occupancy: npt.NDArray[np.float64]
    occupancy_median: float
    dq_per_record: float


def histogram_dqdv(  # pylint: disable=too-many-locals,too-many-statements
    voltage: npt.ArrayLike,
    capacity: npt.ArrayLike,
    *,
    bin_width_mV: float | None = None,  # pylint: disable=invalid-name
    window: Sequence[float] | None = None,
    smooth_kernel: int | None = None,
    sign: float = 1.0,
    phase: float = 0.0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], HistogramInfo]:
    """
    Calculate dQ/dV without differentiating anything, by binning charge by voltage.

    Each record carries the charge passed since the previous one; the charge that passed inside each voltage bin,
    divided by the bin width, is dQ/dV over that bin, so the curve integrates back to the delivered capacity by
    construction. See the block comment above for the method and its measured behaviour.

    The grid covers only the span the half-cycle actually visited, clipped to ``window``. The requested width is
    widened where it is finer than the records (the median record spacing, or one record per bin on average), and the
    result is smoothed with a binomial kernel that is trimmed to fit short curves and conserves area exactly.

    Parameters
    ----------
    voltage : npt.ArrayLike
        Voltages of one half-cycle IN ACQUISITION ORDER; each record's charge increment is the difference from the
        record before it.
    capacity : npt.ArrayLike
        Cumulative capacity of the same records, in mAh/g.
    bin_width_mV : float | None
        Requested bin width in mV; ``HISTOGRAM_BIN_MV`` when None.
    window : Sequence[float] | None
        ``(low, high)`` voltage window to bin within; the visited span when None.
    smooth_kernel : int | None
        Binomial kernel half-width in bins, 0 for none; ``HISTOGRAM_SMOOTH_KERNEL`` when None.
    sign : float
        Display convention applied at the end (+1 on the half-cycle labelled Charge, -1 on Discharge); the magnitude
        does not depend on it.
    phase : float
        Fraction of a bin by which to offset the grid; used to test whether a feature is a property of the grid.

    Returns
    -------
    centres : npt.NDArray[np.float64]
        Bin centres in V; empty when there are too few records or no charge in the window.
    dqdv : npt.NDArray[np.float64]
        The dQ/dV in each bin, in mAh/g/V, with ``sign`` applied.
    info : HistogramInfo
        The bin width actually used, the number of bins and empty bins, the charge in and outside the window, whether
        and why the width was widened, the unvisited span, the occupancy per bin and the charge per record.

    Raises
    ------
    AssertionError
        If the voltages and dQ/dV values differ in length, which the construction makes impossible.
    """
    # READ THE MODULE CONSTANTS AT CALL TIME, not as default arguments. A
    # default is evaluated once when the function is defined, so
    # `smooth_kernel=HISTOGRAM_SMOOTH_KERNEL` freezes whatever the constant
    # was at import and silently ignores any later change — which is the same
    # import-time binding that once left every cycling figure at the wrong
    # size. Setting the constant has to work, because that is how a build
    # flag is meant to be used.
    if bin_width_mV is None:
        bin_width_mV = HISTOGRAM_BIN_MV
    if smooth_kernel is None:
        smooth_kernel = HISTOGRAM_SMOOTH_KERNEL

    v = np.asarray(voltage, float)
    q = np.asarray(capacity, float)
    m = np.isfinite(v) & np.isfinite(q)
    v, q = v[m], q[m]
    info: HistogramInfo = {
        "bin_width_mV": float(bin_width_mV),
        "n_bins": 0,
        "n_empty": 0,
        "charge_in_window": np.nan,
        "charge_total": np.nan,
        "widened": False,
        "widened_by": "",
        "unvisited_mV": 0.0,
    }
    if v.size < 5:
        return np.empty(0), np.empty(0), info

    # Each record carries the charge passed since the previous one. The first
    # record carries none — it is the start of the count, not an increment.
    dq = np.abs(np.diff(q))
    v_lo_all, v_hi_all = v[:-1], v[1:]  # the span the charge was passed ACROSS
    v_mid = 0.5 * (v[1:] + v[:-1])  # the charge was passed BETWEEN them
    good = np.isfinite(dq) & np.isfinite(v_mid)
    dq, v_mid = dq[good], v_mid[good]
    v_lo_all, v_hi_all = v_lo_all[good], v_hi_all[good]
    if dq.size < 4 or not np.any(dq > 0):
        return np.empty(0), np.empty(0), info
    info["charge_total"] = float(dq.sum())

    lo, hi = (
        (float(np.min(v_mid)), float(np.max(v_mid)))
        if window is None
        else (float(window[0]), float(window[1]))
    )
    inside = (v_mid >= lo) & (v_mid <= hi)
    info["charge_in_window"] = float(dq[inside].sum())
    if not np.any(inside) or hi <= lo:
        return np.empty(0), np.empty(0), info

    # --- BIN ONLY WHAT THE HALF-CYCLE ACTUALLY VISITED -------------------
    # The window is computed once per DATASET, deliberately (see
    # `voltage_window`): trimming each half-cycle to its own extremes removes
    # real data from every one of them. But a dataset window is a union, and
    # an individual half-cycle need not reach both ends of it -- on reversing
    # the current the cell jumps by its overpotential, carrying no charge, so
    # a charge step can begin a long way above the window's foot.
    #
    # Measured, NMC111 cell A cycle 5: the discharge before it ended at 3.000
    # V under load, the charge step opens at 3.2847 V with Q = 0.00 for its
    # first two records, and the window starts at 3.050 V. Thirty-seven bins
    # -- 233 mV -- therefore contained NO RECORDS AT ALL, the curve was flat
    # zero across them, and the cubic baseline, with nothing to constrain it,
    # climbed to 48 mAh/g/V in there and booked 5 mAh/g of capacity in a
    # region the cell never entered. That is not a fitting problem; it is a
    # model defined outside its data.
    #
    # So the GRID is built over the visited span, clipped to the window.
    # Empty bins INSIDE that span are kept -- they are real gaps in a region
    # the cell did traverse, and they carry information. This is not the
    # per-half-cycle trim that `voltage_window` warns about: nothing measured
    # is discarded, and the dataset-wide 50 mV trim still applies.
    _seen_lo = float(np.min(np.minimum(v_lo_all[inside], v_hi_all[inside])))
    _seen_hi = float(np.max(np.maximum(v_lo_all[inside], v_hi_all[inside])))
    _lo2, _hi2 = max(lo, _seen_lo), min(hi, _seen_hi)
    if _hi2 - _lo2 > 0:
        info["unvisited_mV"] = ((_lo2 - lo) + (hi - _hi2)) * 1000.0
        lo, hi = _lo2, _hi2

    # A bin narrower than the records themselves cannot be filled. Two floors,
    # and the wider one wins: the median record spacing (local scale), and the
    # width that gives at least HISTOGRAM_MIN_OCCUPANCY records per bin on
    # average across the window (global count). See both constants above.
    step = float(np.median(np.abs(np.diff(np.sort(v_mid))))) if v_mid.size > 2 else 0.0
    width = float(bin_width_mV) / 1000.0
    n_rec = int(np.count_nonzero(inside))
    w_occ = (float(HISTOGRAM_MIN_OCCUPANCY) * (hi - lo) / n_rec) if n_rec > 0 else 0.0
    floor = max(HISTOGRAM_MIN_BIN_FACTOR * step, w_occ)
    if floor > 0 and width < floor:
        width = floor
        info["widened"] = True
        info["widened_by"] = (
            "occupancy"
            if w_occ >= HISTOGRAM_MIN_BIN_FACTOR * step
            else "record spacing"
        )
        info["bin_width_mV"] = width * 1000.0

    # THE PHASE OFFSET IS APPLIED HERE, AFTER THE VISITED-SPAN CLIP.
    # `phase_stable` asks whether a detected feature survives sliding the bin
    # grid by a fraction of a bin — a wiggle that moves with the grid is the
    # grid, not the material. `_rebin_at_phase` implemented that by shifting
    # the WINDOW, and the clip above then overwrote `lo` with `_seen_lo`, the
    # lowest voltage the half-cycle actually visited, which does not depend on
    # the phase at all. Whenever a half-cycle opens above the window's foot —
    # the normal case for a charge step, and the case the clip was written
    # for — all four phases produced a byte-identical grid, every candidate
    # appeared at exactly the same voltage in each, and PHASE_INVARIANCE
    # rejected nothing. Offsetting the grid anchor itself cannot be undone by
    # a later clip.
    _ph = float(phase or 0.0)
    if _ph:
        lo = lo - (_ph - np.floor(_ph)) * width
    n_bins = max(4, int(np.ceil((hi - lo) / width)))
    edges = lo + width * np.arange(n_bins + 1)
    # `weights=dq` is the whole method: the bin's value is the CHARGE that
    # passed inside it, not the number of records that happened to land there.
    if HISTOGRAM_EXACT_CHARGE:
        totals = _charge_in_bins(v_lo_all[inside], v_hi_all[inside], dq[inside], edges)
    else:
        totals, _ = np.histogram(v_mid[inside], bins=edges, weights=dq[inside])
    centres = 0.5 * (edges[:-1] + edges[1:])
    y = totals / width  # mAh/g per volt

    # OCCUPANCY: how many raw records actually landed in each bin.
    #
    # `weights=dq` above is what makes this a charge histogram rather than a
    # counting one, and it is right — but it means the curve carries no record
    # of how much MEASUREMENT is behind each value. That matters, because the
    # bin width is chosen from the MEDIAN record spacing over the half-cycle
    # while the actual spacing varies with dQ/dV across it: records arrive at
    # a fixed charge interval (constant current, time-based logging), so their
    # voltage spacing is dQ_per_record / (dQ/dV) and is WIDEST exactly where
    # the curve is lowest. A bin width that is comfortable on a peak is finer
    # than the records on a shelf, and the bins there alternate between one
    # record and none. Smoothing then spreads charge across the empty ones and
    # returns a curve whose fine structure is the beat between the record
    # spacing and the bin width — a ripple of order 1/occupancy, at a period
    # that moves as the record spacing does, i.e. between cycles.
    #
    # Measured on NMC111 cell A charge, 5 mV requested and widened to the
    # median: occupancy 1.06 rec/bin below 3.9 V but 0.78 above 4.1 V with 26%
    # of bins empty (cycle 5), falling to 0.57 and 42% by cycle 13 as capacity
    # fades and there are fewer records to go round. The raw Q(V) over that
    # same span is a straight line — dQ per record constant to 0.45%, dV per
    # record 6.6-7.1 mV — so there is nothing there to resolve, and the four
    # to five maxima detection finds on that shelf are the beat, not chemistry.
    #
    # So the count is carried alongside the curve and detection is entitled to
    # refuse a region that has fewer measurements than bins. Same family as
    # `sigma_min` from the bin width and `WIDTH_MIN_SAMPLES` from the sampling
    # interval: a statement about what the measurement can support.
    counts, _ = np.histogram(v_mid[inside], bins=edges)
    info["n_bins"] = int(n_bins)
    info["n_empty"] = int(np.sum(totals == 0))
    info["occupancy"] = counts.astype(float)
    info["occupancy_median"] = float(np.median(counts)) if counts.size else np.nan
    # The charge one record carries. On a constant-current step with
    # time-based logging this is a constant (measured 0.45% CV on NMC111), and
    # it is the QUANTUM of the histogram: a bin's value can only be an integer
    # multiple of `dq_per_record / width`. See `quantisation_ripple`.
    _dqi = dq[inside]
    info["dq_per_record"] = (
        float(np.median(_dqi[_dqi > 0])) if np.any(_dqi > 0) else np.nan
    )

    # THE KERNEL IS TRIMMED TO FIT THE CURVE. `np.convolve(..., mode="same")`
    # returns an array of length max(len(signal), len(kernel)) — NOT the
    # length of the signal, which is what "same" reads as. A half-cycle short
    # enough to give fewer bins than the kernel has taps therefore came back
    # with MORE dQ/dV values than voltages, and detection died on
    # `operands could not be broadcast together with shapes (12,) (13,)`
    # rather than skipping a half-cycle that was never a curve. Two of P3
    # cell A's 440 half-cycles do this: five records each, binned at a
    # widened 185 mV into twelve bins, against a thirteen-tap kernel.
    #
    # Trimmed rather than skipped, so the behaviour degrades smoothly: a
    # curve with room for a narrower kernel gets one, and a curve with room
    # for none is left unsmoothed. Either way the array lengths agree, and
    # the binomial kernel still sums to one, so the area is still conserved.
    if smooth_kernel and smooth_kernel > 0 and y.size > 2:
        smooth_kernel = int(min(int(smooth_kernel), (y.size - 1) // 2))
    if smooth_kernel and smooth_kernel > 0 and y.size > 2:
        # A BINOMIAL kernel — the discrete Gaussian — applied to the RESULT,
        # not to the voltage record, so it cannot change which bin a record's
        # charge was counted in. It sums to exactly one, so it conserves the
        # total area exactly: the capacity accounting of this method survives
        # any amount of it. `smooth_kernel` is its half-width in bins.
        #
        # This is not the trial-and-error smoothing the histogram method
        # exists to avoid. That kind is applied to the VOLTAGE before
        # differentiating, where it changes the derivative and the integral
        # together and its parameters are unrecoverable. This is applied
        # afterwards, changes nothing that has been counted, and exists only
        # so that peak DETECTION is not run on counting noise.
        k = np.array([1.0])
        for _ in range(2 * int(smooth_kernel)):
            k = np.convolve(k, [0.5, 0.5])
        y = np.convolve(y, k / k.sum(), mode="same")

    # Belt and braces. Every return above this line is a pair built from the
    # same `edges`, and the one operation that could break that is fixed
    # above — but a curve whose two halves disagree in length is the kind of
    # thing that should never leave this function silently.
    if y.size != centres.size:  # pragma: no cover
        msg = (
            f"histogram_dqdv produced {centres.size} voltages and {y.size} "
            f"dQ/dV values; they are built from one set of bin edges and "
            f"cannot differ."
        )
        raise AssertionError(msg)
    return centres, sign * y, info


def binomial_kernel(half_width: int) -> npt.NDArray[np.float64]:
    """
    Build the discrete Gaussian used to smooth a histogram, normalised to 1.

    Parameters
    ----------
    half_width : int
        Half-width of the kernel in bins; the kernel has ``2 * half_width + 1`` taps.

    Returns
    -------
    npt.NDArray[np.float64]
        Binomial coefficients of order ``2 * half_width``, summing to 1.
    """
    k = np.array([1.0])
    for _ in range(2 * int(half_width)):
        k = np.convolve(k, [0.5, 0.5])
    return k / k.sum()


def quantisation_ripple(
    centres: npt.ArrayLike,
    dqdv: npt.ArrayLike,
    *,
    dq_per_record: float,
    bin_width_V: float,  # pylint: disable=invalid-name
    smooth_kernel: int | None,
    window_bins: int | None = None,
) -> npt.NDArray[np.float64]:
    """
    Estimate how much structure this binning would invent on a perfectly smooth curve.

    THE NULL MODEL. A histogram dQ/dV counts records into voltage bins, and each record carries the same charge, so a
    bin's value before smoothing can only be an integer multiple of ``dq_per_record / bin_width``. Where the bins hold
    one record or none that quantum is the SIZE OF THE CURVE — on NMC111 cell A cycle 5 charge, 0.77 mAh/g into a
    7.2 mV bin is 107 mAh/g/V against a shelf standing at 118 — and the bins alternate between 0, one quantum and two.
    Smoothing damps that telegraph signal but cannot remove it: what comes out is a ripple at the beat period between
    the record spacing and the bin width, which moves between cycles because the record spacing does.

    So: take the delivered curve as the truth, work out where records WOULD have landed if it were exactly that smooth
    (equal charge intervals along its own integral), bin and smooth them the same way, and compare. The difference is
    structure this binning manufactures from a smooth input.

    Nothing here is fitted or tuned. The inputs are this half-cycle's own bin width, its own smoothing kernel and its
    own charge per record; the output is in the same units as the curve, so detection can ask the only question that
    matters — is this maximum bigger than what the binning invents?

    Parameters
    ----------
    centres : npt.ArrayLike
        Bin centres of the delivered curve, in V.
    dqdv : npt.ArrayLike
        The delivered dQ/dV; only its magnitude is used.
    dq_per_record : float
        Charge one record carries, in mAh/g.
    bin_width_V : float
        Bin width actually used, in V.
    smooth_kernel : int | None
        Binomial kernel half-width in bins applied to the curve; 0 or None for none.
    window_bins : int | None
        Width in bins of the local RMS; by default wide enough to contain a beat period.

    Returns
    -------
    npt.NDArray[np.float64]
        Per-bin ripple amplitude (local RMS), aligned with ``centres``; zeros when the curve is too short, the inputs
        are not positive and finite, or fewer than four records would be needed.
    """
    y = np.abs(np.asarray(dqdv, float))
    v = np.asarray(centres, float)
    n = y.size
    if (
        n < 8
        or not np.isfinite(dq_per_record)
        or dq_per_record <= 0
        or not np.isfinite(bin_width_V)
        or bin_width_V <= 0
    ):
        return np.zeros(max(n, 0))

    # Where the records would fall on a curve exactly this smooth.
    q = np.concatenate(([0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(v))))
    q_tot = float(q[-1])
    n_rec = round(q_tot / float(dq_per_record))
    if n_rec < 4:
        return np.zeros(n)
    q_rec = (np.arange(1, n_rec + 1) - 0.5) * float(dq_per_record)
    q_rec = q_rec[q_rec <= q_tot]
    if q_rec.size < 4:
        return np.zeros(n)
    v_rec = np.interp(q_rec, q, v)

    edges = np.empty(n + 1)
    edges[:-1] = v - 0.5 * bin_width_V
    edges[-1] = v[-1] + 0.5 * bin_width_V
    counts, _ = np.histogram(v_rec, bins=edges)
    y_null = counts * float(dq_per_record) / float(bin_width_V)

    # Smooth BOTH the same way, so the comparison isolates the quantisation
    # and not the kernel's own low-pass or its edge droop.
    kk = int(smooth_kernel or 0)
    if kk > 0 and n > 2:
        kk = int(min(kk, (n - 1) // 2))
    if kk > 0 and n > 2:
        k = binomial_kernel(kk)
        y_null = np.convolve(y_null, k, mode="same")
        y_ref = np.convolve(y, k, mode="same")
    else:
        y_ref = y

    resid = y_null - y_ref

    # Local RMS, over a span wide enough to contain a beat period but narrow
    # enough that the amplitude still tracks the curve (it scales as
    # 1/occupancy, so it is largest where the curve is lowest).
    if window_bins is None:
        window_bins = max(9, 2 * (kk if kk > 0 else 4) + 1)
    w = int(window_bins) | 1
    pad = w // 2
    padded = np.pad(resid**2, pad, mode="edge")
    csum = np.concatenate(([0.0], np.cumsum(padded)))
    ms = (csum[w:] - csum[:-w]) / w
    return np.sqrt(np.maximum(ms[:n], 0.0))


def dqdv_sign(step: object) -> float:
    """
    Return Ratatosk's display sign for a half-cycle: +1 on Charge, -1 on Discharge.

    Read off the STEP LABEL, not the direction of travel — on an anode with swapped labels the half-cycle called Charge
    is the one whose voltage falls, and it still carries a positive dQ/dV. Verified against both the LTO (labels
    swapped) and P3 (not swapped) exports.

    Parameters
    ----------
    step : object
        Step label; anything whose string form starts with ``charge`` (any case) is a charge.

    Returns
    -------
    float
        ``1.0`` for a charge step, ``-1.0`` otherwise.
    """
    return 1.0 if str(step).lower().startswith("charge") else -1.0


def rebin_dqdv(
    voltage: npt.ArrayLike,
    dqdv: npt.ArrayLike,
    bin_width_mV: float = 2.0,  # pylint: disable=invalid-name
    weighted: bool | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Re-bin dQ/dV onto a uniform voltage grid.

    On flat-plateau materials (LTO, LFP) the cycler records many points at near-identical voltages, because the voltage
    barely changes between successive capacity increments. That produces duplicate and near-duplicate voltages carrying
    wildly different dQ/dV, depending on whether a sub-resolution dV rounded up or down. Savitzky-Golay cannot repair
    it, because it works on point index and the voltage spacing is grossly uneven; binning onto a regular grid is what
    makes the curve a function of voltage again.

    The bin's value is the |dV|-weighted mean of the records in it, which is sum(dQ)/sum(|dV|) — the charge that bin
    actually passed, per volt. See ``REBIN_WEIGHTED`` for what the unweighted mean did instead. Where every record in a
    bin sits at one voltage there is no span to weight by and the plain mean is used.

    Parameters
    ----------
    voltage : npt.ArrayLike
        Voltages of the records, sorted by voltage.
    dqdv : npt.ArrayLike
        The cycler's dQ/dV for each record.
    bin_width_mV : float
        Width of the grid in mV, starting at the lowest voltage.
    weighted : bool | None
        Weight by each record's voltage span; ``REBIN_WEIGHTED`` when None.

    Returns
    -------
    v_binned : npt.NDArray[np.float64]
        Centres of the bins that hold at least one record.
    dqdv_binned : npt.NDArray[np.float64]
        The dQ/dV of each of those bins; NaN where no record in it is finite.
    """
    if weighted is None:
        weighted = REBIN_WEIGHTED
    bin_width = bin_width_mV / 1000.0
    voltage = np.asarray(voltage, float)
    dqdv = np.asarray(dqdv, float)
    v_min, v_max = voltage.min(), voltage.max()

    bin_edges = np.arange(v_min, v_max + bin_width, bin_width)
    bin_indices = np.digitize(voltage, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, len(bin_edges) - 2)
    w = _record_dv(voltage) if weighted else np.ones_like(voltage)

    v_binned: list[float] = []
    dqdv_binned: list[float] = []

    for i in range(len(bin_edges) - 1):
        mask = bin_indices == i
        if not mask.any():
            continue
        v_binned.append((bin_edges[i] + bin_edges[i + 1]) / 2.0)
        y, ww = dqdv[mask], w[mask]
        ok = np.isfinite(y) & np.isfinite(ww)
        tot = ww[ok].sum() if ok.any() else 0.0
        if ok.any() and tot > 0:
            dqdv_binned.append(float(np.sum(y[ok] * ww[ok]) / tot))
        else:
            # Every record in the bin sits at one voltage, so there is no
            # span to weight by. The mean is all that is left.
            dqdv_binned.append(float(np.nanmean(y)) if ok.any() else np.nan)

    return np.array(v_binned), np.array(dqdv_binned)


class PlateauStructure(TypedDict):
    """The plateaux of V(Q) found by `plateau_structure`."""

    flattest_V: float
    second_flattest_V: float
    separation_mV: float
    n_minima: int


def plateau_structure(
    voltage: npt.ArrayLike, capacity: npt.ArrayLike, n: int = 40
) -> PlateauStructure:
    """
    Read the voltage curve directly to test whether there really is a second plateau.

    A second dQ/dV peak REQUIRES a second plateau in V(Q) — the voltage must flatten, steepen, and flatten again. This
    asks that question of V(Q) rather than of dQ/dV, and needs no smoothing, binning or orientation to do it, because Q
    is a monotonic integral where V is a quantised measurement. It is therefore free of every processing choice that
    could manufacture the feature being tested.

    How to read it, from the LTO triplicate: cell B's charge plateau is flattest at 1.546 +/- 1 mV in cycles 3-10, with
    the second-flattest 1-3 mV away — ONE plateau, sampled twice. ``n_minima`` runs 2-8 per half-cycle at different
    voltages every cycle and every cell. A phase transition does not move, so those are the cycler's 0.1 mV voltage
    resolution showing through 1/(dV/dQ), not chemistry.

    Two further tests no function can do for you, and both matter more than anything above: does the feature recur at
    the SAME voltage in later cycles, and does it appear in the other cells of the triplicate? A feature that fails
    either is not a property of the material.

    Parameters
    ----------
    voltage : npt.ArrayLike
        The RAW voltages of one half-cycle.
    capacity : npt.ArrayLike
        The RAW capacities of the same records, in mAh/g.
    n : int
        Number of points on the uniform capacity grid V(Q) is interpolated onto.

    Returns
    -------
    PlateauStructure
        ``flattest_V`` (where |dV/dQ| is smallest — the peak), ``second_flattest_V`` (the flattest point at least
        15 mAh/g away), their separation in mV and ``n_minima``, the count of interior local minima of |dV/dQ|. With
        fewer than 20 finite records the voltages are NaN and ``n_minima`` is 0.
    """
    v = np.asarray(voltage, float)
    q = np.asarray(capacity, float)
    m = np.isfinite(v) & np.isfinite(q)
    v, q = v[m], q[m]
    if v.size < 20:
        return {
            "flattest_V": np.nan,
            "second_flattest_V": np.nan,
            "separation_mV": np.nan,
            "n_minima": 0,
        }
    o = np.argsort(q, kind="mergesort")
    v, q = v[o], q[o]
    qg = np.linspace(q[5], q[-5], n)
    vg = np.interp(qg, q, v)
    a = np.abs(np.gradient(vg, qg))
    k = int(np.argmin(a[3:-3])) + 3
    far = [i for i in range(3, len(a) - 3) if abs(qg[i] - qg[k]) > 15]
    k2 = far[int(np.argmin(a[far]))] if far else None
    n_min = sum(
        1
        for i in range(2, len(a) - 2)
        if a[i] < a[i - 1] and a[i] < a[i + 1] and a[i] < a[i - 2] and a[i] < a[i + 2]
    )
    return {
        "flattest_V": float(vg[k]),
        "second_flattest_V": float(vg[k2]) if k2 else np.nan,
        "separation_mV": (abs(float(vg[k2]) - float(vg[k])) * 1000.0 if k2 else np.nan),
        "n_minima": int(n_min),
    }


class RebinSensitivity(TypedDict):
    """The apex and area of a curve at several bin widths, from `rebin_sensitivity`."""

    widths: list[float]
    apex_V: list[float]
    apex_height: list[float]
    area: list[float]
    apex_spread_mV: float
    area_spread_frac: float
    apex_stable: bool
    area_stable: bool


def rebin_sensitivity(
    voltage: npt.ArrayLike,
    dqdv: npt.ArrayLike,
    widths: Sequence[float] = (1.0, 2.0, 4.0),
) -> RebinSensitivity:
    """
    Test whether a feature survives a change of bin width, or is the binning.

    A peak in the material is a property of the cell and does not care what grid it was put on. A notch or a shoulder
    that appears at one bin width and not at another is the grid.

    This is NECESSARY AND NOT SUFFICIENT, and the distinction cost a version. It rules out the binning; it says nothing
    about any other fixed stage of the pipeline, so a feature can be perfectly grid-stable and still be manufactured.
    Use `plateau_structure` to settle it.

    Parameters
    ----------
    voltage : npt.ArrayLike
        Voltages of the records, sorted by voltage.
    dqdv : npt.ArrayLike
        The dQ/dV of each record.
    widths : Sequence[float]
        Bin widths to try, in mV.

    Returns
    -------
    RebinSensitivity
        The apex voltage, apex height and area at each width (NaN where fewer than three bins are filled), the apex
        spread in mV, the area spread as a fraction of the median area, and ``apex_stable`` (spread within 10 mV) and
        ``area_stable`` (within 10%).
    """
    apex_v: list[float] = []
    apex_height: list[float] = []
    area: list[float] = []
    for w in widths:
        v, y = rebin_dqdv(voltage, dqdv, bin_width_mV=w)
        if v.size < 3:
            apex_v.append(np.nan)
            apex_height.append(np.nan)
            area.append(np.nan)
            continue
        j = int(np.nanargmax(np.abs(y)))
        apex_v.append(float(v[j]))
        apex_height.append(float(y[j]))
        area.append(float(trapezoid(np.abs(y), v)))
    a = np.array(apex_v, float)
    ar = np.array(area, float)
    # Guarded so a curve too short for any width returns NaN without an all-NaN RuntimeWarning.
    apex_spread_mv = (
        float(np.nanmax(a) - np.nanmin(a)) * 1000.0 if np.isfinite(a).any() else np.nan
    )
    median_area = float(np.nanmedian(ar)) if np.isfinite(ar).any() else np.nan
    area_spread_frac = (
        float((np.nanmax(ar) - np.nanmin(ar)) / median_area)
        if np.isfinite(median_area) and median_area
        else np.nan
    )
    return {
        "widths": list(widths),
        "apex_V": apex_v,
        "apex_height": apex_height,
        "area": area,
        "apex_spread_mV": apex_spread_mv,
        "area_spread_frac": area_spread_frac,
        "apex_stable": bool(apex_spread_mv <= 10.0),
        "area_stable": bool(area_spread_frac <= 0.10),
    }


# Orient the plateau records that the voltage record sends backwards.
#
# On a two-phase plateau the true dV per record falls below the cycler's
# 0.1 mV voltage resolution, so the recorded voltage wobbles: in LTO cell A
# cycle 1's charge, 113 of 401 records (28%) step BACKWARDS in voltage while
# the cell is charging steadily. The instrument still divides its positive
# dQ by that negative dV, so those records carry a dQ/dV of the wrong sign
# and, because dV is tiny, a magnitude 100-200x the honest records' — median
# |dQ/dV| of 2433 against 13.
#
# Preprocessing then SORTS BY VOLTAGE, which interleaves them with the
# forward records at the same voltages, and Savitzky-Golay averages across
# two populations of opposite sign. That is the up-and-down pattern on the
# first cycle; at the LTO plateau it is worse than cosmetic, because the
# smoothed curve crosses zero and the peak comes out INVERTED (+299 on one
# flank, -1233 at the apex).
#
# The records themselves are sound. Through every one of those 113 the
# current is constant at -0.206 mA and the capacity counter rises
# monotonically: the cell is doing exactly one thing. Only the sign of a
# sub-resolution dV is in doubt, so only the sign is corrected, and only
# where the current has NOT reversed and charge is still accumulating. A
# genuine reversal — current or charge actually going backwards — is left
# exactly as recorded, because that is a finding, and `analyse.reversals`
# reads it from the raw records before any of this runs.
#
# Set False to reproduce 1.8.7, which had no such step.
ORIENT_PLATEAU_RECORDS = True


def orient_dqdv(
    df_step: pd.DataFrame,
    direction: float,
    *,
    capacity_col: str | None = None,
    current_col: str = "Current(A)",
) -> tuple[pd.DataFrame, int]:
    """
    Give every record the sign its own half-cycle's honest records carry.

    The target sign is that of the median dQ/dV of the records whose voltage moved the way the half-cycle is going (or
    of the summed dQ/dV if fewer than three did). A record whose voltage stepped backwards is re-signed only if the
    current has not reversed and the capacity has not decreased, so a genuine reversal is never rectified into a peak.
    Operates in ACQUISITION order, before any sort, because it is the sort that mixes the two populations. Disabled by
    ``ORIENT_PLATEAU_RECORDS``.

    Parameters
    ----------
    df_step : pd.DataFrame
        One half-cycle's records with ``Voltage`` and ``dQ/dV`` columns, in acquisition order.
    direction : float
        Measured direction of the half-cycle, +1 rising or -1 falling.
    capacity_col : str | None
        Capacity column; a record where it decreases is not re-signed.
    current_col : str
        Current column; a record whose current sign differs from the median's is not re-signed.

    Returns
    -------
    df : pd.DataFrame
        A copy with corrected ``dQ/dV`` if any record was re-signed, otherwise ``df_step`` itself.
    n_oriented : int
        Number of records re-signed.
    """
    if not ORIENT_PLATEAU_RECORDS or len(df_step) < 3:
        return df_step, 0
    d = df_step
    v = pd.to_numeric(d["Voltage"], errors="coerce").to_numpy()
    y = pd.to_numeric(d["dQ/dV"], errors="coerce").to_numpy()
    if not np.isfinite(y).any():
        return df_step, 0

    dv = np.diff(v, prepend=v[0])
    forward = np.sign(dv) == np.sign(direction)
    # The target sign comes from the records whose voltage moved the way the
    # half-cycle is going: those are the ones whose dQ/dV sign is not in
    # question. Fall back to the signed area if there are too few.
    ref = y[forward & np.isfinite(y)]
    target = np.sign(np.median(ref)) if ref.size >= 3 else np.sign(np.nansum(y))
    if target == 0:
        return df_step, 0

    # Charge still going the same way? Both tests must pass, so a genuine
    # reversal is never quietly rectified into a peak.
    ok = ~forward & np.isfinite(y) & (np.sign(y) != target)
    if current_col in d.columns:
        i = pd.to_numeric(d[current_col], errors="coerce").to_numpy()
        i_ref = np.nanmedian(i)
        if np.isfinite(i_ref) and i_ref != 0:
            ok &= np.sign(i) == np.sign(i_ref)
    if capacity_col and capacity_col in d.columns:
        q = pd.to_numeric(d[capacity_col], errors="coerce").to_numpy()
        dq = np.diff(q, prepend=q[0])
        ok &= ~(dq < 0)  # NaN-safe: only a real decrease disqualifies

    n = int(ok.sum())
    if not n:
        return df_step, 0
    out = d.copy()
    yy = y.copy()
    yy[ok] = np.abs(yy[ok]) * target
    out["dQ/dV"] = yy
    return out, n


def _trailing_run(mask: npt.ArrayLike) -> int:
    """
    Count how many entries at the end of ``mask`` are true, stopping at the first false.

    Parameters
    ----------
    mask : npt.ArrayLike
        Boolean values in order.

    Returns
    -------
    int
        Length of the trailing run of true values.
    """
    values = np.asarray(mask, dtype=bool)
    k, n = len(values) - 1, 0
    while k >= 0 and bool(values[k]):
        n += 1
        k -= 1
    return n


def strip_cv_hold(df_step: pd.DataFrame) -> tuple[pd.DataFrame, int, str]:
    """
    Drop the trailing constant-voltage hold.

    Operates in ACQUISITION order (the frame's own index), because the hold is defined by what happened last in time,
    not by where it sits in voltage. Where a current column exists the hold is the trailing run of records whose
    current has decayed below ``CV_CURRENT_FRACTION`` of the step median; otherwise it is the trailing run whose
    voltage step is below ``CV_DV_FRACTION`` of the median non-zero step. Runs shorter than ``CV_MIN_POINTS`` are left
    alone, and the whole step is disabled by ``EXCLUDE_CV_HOLD``.

    Parameters
    ----------
    df_step : pd.DataFrame
        One half-cycle's records with a ``Voltage`` column and optionally a current column (``Current(A)``,
        ``Current`` or ``current(A)``).

    Returns
    -------
    df : pd.DataFrame
        The records without the hold, sorted by index; ``df_step`` itself when nothing is removed.
    n_removed : int
        Number of records removed.
    how : str
        The criterion used: ``"current decay"``, ``"voltage stall"``, ``"no criterion"`` or ``"off"``.
    """
    if not EXCLUDE_CV_HOLD or len(df_step) < 2 * CV_MIN_POINTS:
        return df_step, 0, "off"
    d = df_step.sort_index()

    cur_col = next(
        (c for c in ("Current(A)", "Current", "current(A)") if c in d.columns), None
    )
    if cur_col is not None:
        i = pd.to_numeric(d[cur_col], errors="coerce").abs().to_numpy()
        if np.isfinite(i).sum() >= CV_MIN_POINTS:
            med = np.nanmedian(i)
            if np.isfinite(med) and med > 0:
                n = _trailing_run(
                    np.nan_to_num(i, nan=np.inf) < med * CV_CURRENT_FRACTION
                )
                if n >= CV_MIN_POINTS:
                    return d.iloc[: len(d) - n], n, "current decay"
                return df_step, 0, "current decay"

    v = pd.to_numeric(d["Voltage"], errors="coerce").to_numpy()
    dv = np.abs(np.diff(v))
    pos = dv[dv > 0]
    if pos.size == 0:
        return df_step, 0, "no criterion"
    med = np.median(pos)
    n = _trailing_run(np.r_[False, dv < med * CV_DV_FRACTION])
    if n >= CV_MIN_POINTS:
        return d.iloc[: len(d) - n], n, "voltage stall"
    return df_step, 0, "voltage stall"


# =============================================================================
# NEW IN 1.9.0 — measurement only
# =============================================================================


@dataclass
class Reversal:  # pylint: disable=invalid-name
    """
    One contiguous run where the potential moved the wrong way.

    Attributes
    ----------
    i0 : int
        Index of the first reversed step, in acquisition order.
    i1 : int
        Inclusive index of the last reversed step.
    charge : float
        Charge passed during the run, in mAh/g.
    v_start : float
        Voltage at the start of the run.
    v_end : float
        Voltage at the end of the run.
    span_mV : float
        Widest excursion, ``|v_end - v_start|``, in mV.
    seconds : float
        Duration of the run; NaN without a ``Time`` column.
    at_full_current : bool
        Whether |I| was still at the step median, i.e. not a constant-voltage taper.
    n_records : int
        Number of reversed steps.
    """

    i0: int
    i1: int
    charge: float
    v_start: float
    v_end: float
    span_mV: float
    seconds: float
    at_full_current: bool
    n_records: int

    def record(self) -> ReversalRecord:
        """
        Write the run as a plain record, for a table.

        Returns
        -------
        ReversalRecord
            The run's fields, in order.
        """
        return cast("ReversalRecord", asdict(self))


class ReversalRecord(TypedDict):  # pylint: disable=invalid-name
    """A `Reversal` as a plain record; see `Reversal` for the fields."""

    i0: int
    i1: int
    charge: float
    v_start: float
    v_end: float
    span_mV: float
    seconds: float
    at_full_current: bool
    n_records: int


@dataclass
class HalfCycleSignal:  # pylint: disable=invalid-name,too-many-instance-attributes
    """
    Everything one half-cycle contributes, measured and processed.

    Attributes
    ----------
    cycle : int
        Cycle number.
    step : str
        Step label, ``Charge`` or ``Discharge``.
    direction : float
        +1 if the voltage rose, -1 if it fell. MEASURED, never read off the label.
    voltage : npt.NDArray[np.float64]
        Voltage axis of the processed curve.
    dqdv_raw : npt.NDArray[np.float64]
        The dQ/dV before despiking and smoothing (the same as ``dqdv`` on the histogram path).
    dqdv : npt.NDArray[np.float64]
        The processed dQ/dV.
    capacity : float
        Capacity from the cycler's counter, in mAh/g.
    n_records_raw : int
        Number of raw records in the half-cycle.
    cv_points_removed : int
        Records removed as a constant-voltage hold.
    cv_method : str
        How the hold was identified; see `strip_cv_hold`.
    n_spikes : int
        Spikes replaced on the derivative path.
    n_oriented : int
        Records whose dQ/dV sign was corrected because the plateau sent the recorded voltage backwards while the cell
        kept charging; see `orient_dqdv`. A large number is a flat plateau, not a fault.
    dqdv_method : str
        Which path produced the curve, ``histogram`` or ``derivative``.
    bin_width_mV : float
        Histogram bin width actually used (it is widened where the records are sparser than requested).
    n_empty_bins : int
        Histogram bins that came back empty. With ``bin_width_mV``, how to tell a well-chosen binning from one too fine.
    charge_outside_window : float
        HOW MUCH CHARGE THE ANALYSIS WINDOW LEFT OUT, in mAh/g. The first thing to look at when integral fidelity is
        below one: it separates "the curve cannot represent this charge" from "this charge is outside the voltage range
        analysed", and only the second is something the operator can do anything about.
    occupancy : npt.NDArray[np.float64]
        Raw records per bin, aligned with ``voltage``; empty on the derivative path. Says whether a wiggle is a
        measurement.
    rebin_at_phase : Callable[[float], tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] | None
        Rebuilds the curve with the bin edges moved by a fraction of a bin; None off the histogram path. See
        ``detect.PHASE_INVARIANCE``.
    smoothed : bool
        Whether smoothing was applied.
    reversals : list[Reversal]
        Every contiguous run where the potential moved against the half-cycle's direction.
    note : str
        Why no curve was produced, if none was.
    """

    cycle: int
    step: str
    direction: float
    voltage: npt.NDArray[np.float64] = field(default_factory=lambda: np.empty(0))
    dqdv_raw: npt.NDArray[np.float64] = field(default_factory=lambda: np.empty(0))
    dqdv: npt.NDArray[np.float64] = field(default_factory=lambda: np.empty(0))
    capacity: float = float("nan")
    n_records_raw: int = 0
    cv_points_removed: int = 0
    cv_method: str = "off"
    n_spikes: int = 0
    n_oriented: int = 0
    dqdv_method: str = ""
    bin_width_mV: float = float("nan")
    n_empty_bins: int = 0
    charge_outside_window: float = float("nan")
    occupancy: npt.NDArray[np.float64] = field(default_factory=lambda: np.empty(0))
    rebin_at_phase: (
        Callable[[float], tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]
        | None
    ) = None
    smoothed: bool = False
    reversals: list[Reversal] = field(default_factory=list)
    note: str = ""

    @property
    def reversed_charge_at_current(self) -> float:
        """
        Charge passed backwards while the current was still at full constant current.

        Returns
        -------
        float
            Total charge of the reversals at full current, in mAh/g.
        """
        return float(sum(r.charge for r in self.reversals if r.at_full_current))

    @property
    def widest_reversal_mV(self) -> float:
        """
        Widest voltage excursion of any reversal.

        Returns
        -------
        float
            Largest ``span_mV`` of the reversals, or 0 if there are none.
        """
        return float(max((r.span_mV for r in self.reversals), default=0.0))


def reversals(
    df_step: pd.DataFrame,
    direction: float,
    *,
    capacity_col: str | None = None,
    min_records: int = 1,
) -> list[Reversal]:
    """
    Inventory every contiguous run where the voltage moves against ``direction``.

    Works in ACQUISITION order. ``direction`` must come from ``Dataset.step_direction`` — measured — never from the step
    label. This measures and records; classifying a run as a plateau, a constant-voltage hold or a fault is left to
    ``analyse``.

    Parameters
    ----------
    df_step : pd.DataFrame
        One half-cycle's records with a ``Voltage`` column and optionally a current column (``Current(A)``,
        ``Current`` or ``current(A)``) and ``Time``.
    direction : float
        Measured direction of the half-cycle, +1 rising or -1 falling.
    capacity_col : str | None
        Capacity column used to measure the charge passed during each run; NaN without it.
    min_records : int
        Shortest run, in reversed steps, to report.

    Returns
    -------
    list[Reversal]
        One entry per run, in order; empty with fewer than three records.
    """
    d = df_step.sort_index()
    v = pd.to_numeric(d["Voltage"], errors="coerce").to_numpy(dtype=float)
    n = v.size
    if n < 3:
        return []

    q: npt.NDArray[np.float64] | None = None
    if capacity_col and capacity_col in d.columns:
        q = pd.to_numeric(d[capacity_col], errors="coerce").to_numpy(dtype=float)

    cur_col = next(
        (c for c in ("Current(A)", "Current", "current(A)") if c in d.columns), None
    )
    i_abs = (
        pd.to_numeric(d[cur_col], errors="coerce").abs().to_numpy() if cur_col else None
    )
    med_i = (
        float(np.nanmedian(i_abs[np.isfinite(i_abs)]))
        if i_abs is not None and np.isfinite(i_abs).any()
        else np.nan
    )

    secs: npt.NDArray[np.floating] | None = None
    if "Time" in d.columns:
        t = pd.to_timedelta(d["Time"].astype(str), errors="coerce")
        if t.notna().any():
            secs = t.dt.total_seconds().to_numpy(dtype=float)

    back = (np.diff(v) * direction) < 0
    out: list[Reversal] = []
    k = 0
    while k < back.size:
        if not back[k]:
            k += 1
            continue
        j = k
        while j + 1 < back.size and back[j + 1]:
            j += 1
        charge = (
            float(np.nansum(np.abs(np.diff(q[k : j + 2]))))
            if q is not None
            else float("nan")
        )
        dt = (
            float(secs[j + 1] - secs[k])
            if secs is not None and np.isfinite(secs[k]) and np.isfinite(secs[j + 1])
            else float("nan")
        )
        full = bool(
            np.isfinite(med_i)
            and med_i > 0
            and i_abs is not None
            and np.nanmedian(i_abs[k : j + 2]) > 0.99 * med_i
        )
        if (j - k + 1) >= min_records:
            out.append(
                Reversal(
                    i0=int(k),
                    i1=int(j),
                    charge=charge,
                    v_start=float(v[k]),
                    v_end=float(v[j + 1]),
                    span_mV=float(abs(v[j + 1] - v[k]) * 1000.0),
                    seconds=dt,
                    at_full_current=full,
                    n_records=int(j - k + 1),
                )
            )
        k = j + 1
    return out


# --- the cut-off approach, and trimming it -------------------------------
# A galvanostatic half-cycle ENDS ON A VOLTAGE. As the cell approaches that
# cut-off, dV/dQ collapses and dQ/dV therefore climbs — steeply, and for
# reasons that are protocol rather than chemistry. Measured on NNM cell C,
# median curve height near the TERMINATING end relative to that half-cycle's
# own median:
#
#     within  20 mV      charge 5.22x     discharge 2.25x
#     within  50 mV      charge 3.78x     discharge 2.47x
#     within 100 mV      charge 1.95x     discharge 2.16x
#     within 300 mV      charge 1.37x     discharge 1.51x
#
# Left in, that rise is fitted as a peak, and the cubic baseline strains to
# follow what the peaks cannot — which is where the non-convergence came from
# (40% of fits reaching the 20,000-evaluation ceiling). Trimming it is the
# same argument the pipeline already makes about a constant-voltage hold:
# charge passed at the voltage limit is real, and is not a redox feature.
# OFF BY DEFAULT, and the reason is a negative result worth keeping.
#
# The mechanism is real: a half-cycle ends on a VOLTAGE, and as the cell
# reaches it dV/dQ collapses so dQ/dV climbs. Removing that rise measurably
# helps — on 30 cycles of NNM cell C an extra 50-100 mV took the quadratic
# baseline from 66% of fits converging to 87-89%, and dropped the median peak
# count from 5 to 4 by removing a component that was fitting the cut-off.
#
# What does NOT work is measuring the trim automatically. Across all 100
# cycles the rule's answer is BIMODAL: half the half-cycles want nothing and
# most of the rest saturate at the 200 mV cap, with nothing in between, and no
# pattern in cycle number —
#
#     median trim by cycle band   charge   discharge
#         1-20                     180        160
#        21-40                       0        150
#        41-60                       0          0
#        61-80                     190          0
#        81-100                      0          0
#
#     50% of charge and 51% of discharge half-cycles trim zero;
#     the 75th percentile is 200 mV, the cap.
#
# That is not a boundary being measured. It is a threshold flipping on and off
# depending on where the interior median happens to fall, and applying its
# median across a dataset would trim a physically arbitrary amount. A 30-cycle
# sample looked clean and was not: see the audit note.
#
# So the machinery stays, the default does not. Set TERMINAL_TRIM = True and
# TERMINAL_TRIM_FIXED_MV to a value you have LOOKED AT for your protocol —
# §A11 has the evidence and the procedure. Automatic detection of the cut-off
# approach is unfinished work, not a solved problem.
TERMINAL_TRIM = False
# When TERMINAL_TRIM is on, trim this fixed span off each half-cycle's
# TERMINATING end (high for charge, low for discharge). None = use the
# measured rule below, which the note above explains is not reliable.
TERMINAL_TRIM_FIXED_MV = 75.0
# How far above the INTERIOR median a 20 mV band must stand to still be the
# cut-off approach, and the most of the window that may be removed at an end.
#
# CALIBRATED ON THE CURVES THE PIPELINE ACTUALLY BUILDS — which already have
# `voltage_window`'s 50 mV off each end, so the sharpest part of the rise is
# gone before this ever sees it. Measured on those curves the elevation is
# gentle and broad (1.5-2.1x the interior, still 1.5x at 200 mV), not the
# 5x spike the raw record shows. Judging a 20 mV BAND rather than the single
# end point is what makes it measurable at all.
#
# Median trim found, NNM cell C against LTO cell A:
#
#   factor   NNM charge   NNM discharge   LTO charge   LTO discharge
#    1.1      (0, 200)      (200, 0)        (0, 0)        (0, 0)
#    1.2      (0, 200)      (200, 0)        (0, 0)        (0, 0)
#    1.3      (0, 180)      (200, 0)        (0, 0)        (0, 0)
#    1.4      (0, 120)      (150, 0)        (0, 0)        (0, 0)
#    1.5      (0, 100)      (  0, 0)        (0, 0)        (0, 0)
#
# Two things decide 1.4. Below it the rule SATURATES at the 10% cap (200 mV
# of a 2.15 V window) — that is "trim everything allowed", not a measurement.
# Above it the discharge side drops to nothing. 1.4 is the only value that
# returns a bounded answer on both steps.
#
# And at EVERY factor in that range LTO trims nothing, on both steps. The rule
# does not fire on a sharp two-phase profile at all, so this cannot reach the
# calibration dataset — that is a property of the rule, not of a tuned number.
TERMINAL_TRIM_FACTOR = 1.4
TERMINAL_TRIM_MAX_FRACTION = 0.10
TERMINAL_TRIM_BAND_MV = 20.0
# The middle of the curve, used as "the interior" the ends are judged against.
TERMINAL_TRIM_INTERIOR = (0.2, 0.8)


def trim_terminals(  # pylint: disable=too-many-arguments
    signal_report: dict[tuple[int, str], HalfCycleSignal],
    terminal_trim_fixed_mv: float | None,
    states: tuple[str, ...] = ("Charge", "Discharge"),
    min_points: int = 20,
    *,
    factor: float | None = None,
    max_fraction: float | None = None,
    band_mV: float | None = None,  # pylint: disable=invalid-name
) -> dict[str, tuple[float, float]]:
    """
    Trim the cut-off approach off each half-cycle's terminating end, per step, in place.

    A half-cycle ends on a voltage, and as the cell reaches it dV/dQ collapses so dQ/dV climbs; that rise is protocol,
    not chemistry. Charge terminates high and discharge low, so the trim is decided per step. With a fixed span that
    span is removed from the terminating end; otherwise `terminal_trim` is measured on every half-cycle with more than
    ``min_points`` points and the step's MEDIAN is applied to all of them, so the voltage axis stays common within a
    step. This is Cell 4 of the notebook, after ``TRIM THE CUT-OFF APPROACH``; see ``TERMINAL_TRIM`` for why it is off
    by default.

    Parameters
    ----------
    signal_report : dict[tuple[int, str], HalfCycleSignal]
        Signals keyed by ``(cycle, step)``; trimmed signals replace the originals.
    terminal_trim_fixed_mv : float | None
        Fixed span to trim in mV; None or 0 to measure it.
    states : tuple[str, ...]
        Steps to trim.
    min_points : int
        A half-cycle needs more than this many points to contribute to the measured trim.
    factor : float | None
        Passed to `terminal_trim`.
    max_fraction : float | None
        Passed to `terminal_trim`.
    band_mV : float | None
        Passed to `terminal_trim`.

    Returns
    -------
    dict[str, tuple[float, float]]
        The ``(low, high)`` span in V trimmed for each step that has half-cycles and, when measuring, at least one long
        enough to measure.
    """
    trims: dict[str, tuple[float, float]] = {}
    for state in states:
        mine = [sig for (_cycle, step), sig in signal_report.items() if step == state]
        if not mine:
            continue
        if terminal_trim_fixed_mv:
            low_v = (terminal_trim_fixed_mv / 1000.0) if state == "Discharge" else 0.0
            high_v = (terminal_trim_fixed_mv / 1000.0) if state == "Charge" else 0.0
        else:
            measured = [
                terminal_trim(
                    sig.voltage,
                    sig.dqdv,
                    factor=factor,
                    max_fraction=max_fraction,
                    band_mV=band_mV,
                )
                for sig in mine
                if np.size(sig.voltage) > min_points
            ]
            if not measured:
                continue
            low_v = float(np.median([low for low, _ in measured]))
            high_v = float(np.median([high for _, high in measured]))
        trims[state] = (low_v, high_v)
        if low_v <= 0.0 and high_v <= 0.0:
            continue
        for key in [key for key in signal_report if key[1] == state]:
            signal_report[key] = apply_terminal_trim(signal_report[key], low_v, high_v)
    return trims


def terminal_trim(
    voltage: npt.ArrayLike,
    dqdv: npt.ArrayLike,
    *,
    factor: float | None = None,
    max_fraction: float | None = None,
    band_mV: float | None = None,  # pylint: disable=invalid-name
) -> tuple[float, float]:
    """
    Measure how far in from each end the curve is still the cut-off approach.

    Steps inward in ``band_mV`` bands while the band's MEDIAN |dQ/dV| stands above ``factor`` x the interior median (the
    middle ``TERMINAL_TRIM_INTERIOR`` of the points), and stops at the first band that does not, or at ``max_fraction``
    of the voltage span.

    The rule TARGETS ITSELF, which is the reason to trust it: a half-cycle has only one cut-off, so only the terminating
    end trims. On the NNM triplicate it returns (0, 120 mV) on CHARGE and (150 mV, 0) on DISCHARGE — the high end for
    charge, the low end for discharge — and (0, 0) on every LTO half-cycle, which has no such rise. Neither was put in
    by hand. See ``TERMINAL_TRIM`` for why its median across a whole run is not used by default.

    Parameters
    ----------
    voltage : npt.ArrayLike
        Voltage axis of the curve, rising.
    dqdv : npt.ArrayLike
        The dQ/dV on that axis; only its magnitude is used.
    factor : float | None
        Elevation above the interior median that still counts as the approach; ``TERMINAL_TRIM_FACTOR`` when None.
    max_fraction : float | None
        Most of the span that may be removed at either end; ``TERMINAL_TRIM_MAX_FRACTION`` when None.
    band_mV : float | None
        Width of each band in mV; ``TERMINAL_TRIM_BAND_MV`` when None.

    Returns
    -------
    tuple[float, float]
        ``(low, high)``: the span in V to remove at the bottom and top of the axis. ``(0, 0)`` with fewer than 40 points,
        mismatched lengths, a non-positive band, interior or span.
    """
    factor = TERMINAL_TRIM_FACTOR if factor is None else factor
    max_fraction = TERMINAL_TRIM_MAX_FRACTION if max_fraction is None else max_fraction
    band = (TERMINAL_TRIM_BAND_MV if band_mV is None else band_mV) / 1000.0
    v = np.asarray(voltage, float)
    y = np.abs(np.asarray(dqdv, float))
    n = v.size
    if n < 40 or y.size != n or band <= 0:
        return 0.0, 0.0
    a, b = (int(TERMINAL_TRIM_INTERIOR[0] * n), int(TERMINAL_TRIM_INTERIOR[1] * n))
    interior = float(np.median(y[a:b])) if b > a else float("nan")
    if not np.isfinite(interior) or interior <= 0:
        return 0.0, 0.0
    span = float(v[-1] - v[0])
    if not np.isfinite(span) or span <= 0:
        return 0.0, 0.0
    cap = max_fraction * span
    thr = factor * interior

    def _walk(from_low: bool) -> float:
        """
        Step inward from one end while each band stays elevated.

        Parameters
        ----------
        from_low : bool
            Walk up from the lowest voltage if True, down from the highest otherwise.

        Returns
        -------
        float
            Span in V found to be elevated.
        """
        d = (v - v[0]) if from_low else (v[-1] - v)
        step, out = band, 0.0
        while step <= cap:
            m = (d >= step - band) & (d < step)
            if m.sum() < 2:
                break
            if float(np.median(y[m])) <= thr:
                break
            out = step
            step += band
        return float(out)

    return _walk(True), _walk(False)


def apply_terminal_trim(
    sig: HalfCycleSignal, low_v: float, high_v: float
) -> HalfCycleSignal:
    """
    Remove the cut-off approach from a half-cycle's curve.

    ``capacity`` is NOT changed. It is the cycler's count of what the cell delivered, and the whole point of trimming is
    that some of that charge is no longer represented in the curve — which is exactly what
    ``quality.integral_fidelity`` then reports. Silently reducing the capacity to match would hide the thing this is
    meant to surface.

    Parameters
    ----------
    sig : HalfCycleSignal
        The half-cycle to trim.
    low_v : float
        Span in V to remove above the lowest voltage.
    high_v : float
        Span in V to remove below the highest voltage.

    Returns
    -------
    HalfCycleSignal
        A copy with ``voltage``, ``dqdv`` and (when aligned) ``dqdv_raw`` trimmed; ``sig`` itself when it has no curve,
        both spans are non-positive, or fewer than 10 points would be left.
    """
    v = np.asarray(sig.voltage, float)
    if v.size == 0 or (low_v <= 0 and high_v <= 0):
        return sig
    keep = (v >= v.min() + low_v) & (v <= v.max() - high_v)
    if keep.sum() < 10:  # nothing usable would be left
        return sig
    return replace(
        sig,
        voltage=v[keep],
        dqdv=np.asarray(sig.dqdv, float)[keep],
        dqdv_raw=(
            np.asarray(sig.dqdv_raw, float)[keep]
            if np.size(sig.dqdv_raw) == v.size
            else sig.dqdv_raw
        ),
    )


def voltage_window(
    dataset: Dataset,
    voltage_trim_mV: float = 50,  # pylint: disable=invalid-name
) -> tuple[float, float]:
    """
    Calculate the trimmed voltage window, ONCE PER DATASET.

    This is not a detail. 1.8.7 takes the min and max over the whole cleaned frame and trims 50 mV from each end, then
    clips every half-cycle to that one window. Computing it per half-cycle instead — the obvious-looking thing — trims
    50 mV off each half-cycle's own extremes and silently removes real data from every one of them.

    Verified against the 1.8.7 output: P3 cell A spans 1.9972-4.2517, giving a window of 2.0472-4.2017, and the
    reference processed_dqdv.csv spans 2.0472-4.2013.

    Parameters
    ----------
    dataset : Dataset
        The dataset; its ``clean_df`` ``Voltage`` column is read.
    voltage_trim_mV : float
        Trim in mV off each end. If that would leave no window, 1.8.7's 10 mV is used instead.

    Returns
    -------
    tuple[float, float]
        ``(low, high)`` voltage window.

    Raises
    ------
    ValueError
        If the dataset has no cleaned frame.
    """
    if dataset.clean_df is None:
        msg = f"{dataset.name}: no cleaned data to take a voltage window from."
        raise ValueError(msg)
    v = pd.to_numeric(dataset.clean_df["Voltage"], errors="coerce")
    lo, hi = float(v.min()), float(v.max())
    trim = voltage_trim_mV / 1000.0
    if lo + trim >= hi - trim:  # 1.8.7 falls back to a 10 mV trim
        trim = 0.010
    return lo + trim, hi - trim


# Which dQ/dV the pipeline analyses. Both paths produce the same thing — a
# voltage axis and a dQ/dV on it — so everything downstream is unchanged.
#
#   "derivative"  the CYCLER's dQ/dV column, sorted, rebinned, despiked and
#                 smoothed. 1.8.x behaviour, and what every earlier Ratatosk
#                 result was computed with.
#   "histogram"   `histogram_dqdv`: charge binned by voltage, no derivative,
#                 no smoothing parameters, no sign correction needed.
#
# The default is chosen on measured voltage reconstruction, not on preference
# — see `quality.voltage_reconstruction` and the appendix.
DQDV_METHOD = "histogram"
DQDV_METHODS = ("derivative", "histogram")


class Curve(TypedDict, total=False):
    """
    A processed half-cycle curve, as returned by `preprocess_half_cycle`.

    ``occupancy`` and ``rebin_at_phase`` are present only on the histogram path.
    """

    voltage: npt.NDArray[np.float64]
    dqdv_raw: npt.NDArray[np.float64]
    dqdv: npt.NDArray[np.float64]
    occupancy: npt.NDArray[np.float64] | None
    rebin_at_phase: Callable[
        [float], tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
    ]


class PreprocessInfo(TypedDict, total=False):
    """
    What `preprocess_half_cycle` did to a half-cycle, and why it returned no curve if it did not.

    The histogram keys (``bin_width_mV``, ``n_empty_bins``, ``charge_outside_window``) are present only on that path, and
    ``n_spikes`` and ``smoothed`` only when a curve was produced.
    """

    n_cv: int
    cv_method: str
    raw_n: int
    n_spikes: int
    n_oriented: int
    smoothed: bool
    dqdv_method: str
    note: str
    bin_width_mV: float
    n_empty_bins: int
    charge_outside_window: float


def preprocess_half_cycle(  # pylint: disable=too-many-locals
    df_step: pd.DataFrame,
    params: PreprocessParams,
    *,
    direction: float,
    window: tuple[float, float],
    capacity_col: str | None = None,
    step: str | None = None,
) -> tuple[Curve | None, PreprocessInfo]:
    """
    Process one half-cycle from raw records to a curve ready for detection.

    Two paths, selected by ``params["dqdv_method"]`` or ``DQDV_METHOD``.

    DERIVATIVE. The order of operations is 1.8.7's exactly — strip the constant-voltage hold in acquisition order, THEN
    sort by voltage, trim, rebin, despike, smooth — because changing it would change every fitted value. Plateau records
    whose voltage stepped backwards are re-signed first (`orient_dqdv`), and the sort is stable so that tied voltages
    keep acquisition order.

    HISTOGRAM. Strip the constant-voltage hold, then bin the charge by voltage. No sort (a histogram is order-free), no
    rebin (the bin IS the rebin), no despike and no smoothing beyond the binomial kernel, and no `orient_dqdv` — a
    record's charge lands in the bin for the voltage it was measured at whichever way the voltage happened to be moving.

    Parameters
    ----------
    df_step : pd.DataFrame
        One half-cycle's records in acquisition order, with ``Voltage``, ``dQ/dV`` (derivative path) and the capacity
        column (histogram path).
    params : PreprocessParams
        Preprocessing parameters, as from `auto_preprocess_params` plus ``dqdv_method``.
    direction : float
        Measured direction of the half-cycle, +1 rising or -1 falling.
    window : tuple[float, float]
        Dataset-wide voltage window from `voltage_window`.
    capacity_col : str | None
        Capacity column; chosen from ``step`` when None.
    step : str | None
        Step label, which sets the sign of the histogram curve; +1 when None.

    Returns
    -------
    curve : Curve | None
        The processed curve, or None if there was not enough data for one.
    info : PreprocessInfo
        What was done: records removed as a constant-voltage hold and how, the raw record count, spikes replaced,
        records re-signed, whether smoothing was applied, the path, histogram diagnostics, and a note saying why no
        curve was produced.

    Raises
    ------
    ValueError
        If ``dqdv_method`` is not one of ``DQDV_METHODS``.
    """
    raw_n = len(df_step)
    stripped, n_cv, how = strip_cv_hold(df_step)

    method = str(params.get("dqdv_method") or DQDV_METHOD).lower()
    if method not in DQDV_METHODS:
        msg = f"dqdv_method must be one of {DQDV_METHODS}, not {method!r}"
        raise ValueError(msg)

    if method == "histogram":
        qcol = capacity_col or (
            "Discharge_Capacity"
            if str(step).lower().startswith("dis")
            else "Charge_Capacity"
        )
        if qcol not in stripped.columns:
            return None, {
                "n_cv": n_cv,
                "cv_method": how,
                "raw_n": raw_n,
                "n_oriented": 0,
                "dqdv_method": method,
                "note": f"no {qcol} column for the histogram path",
            }
        bw = (
            params.get("histogram_bin_mV")
            or params.get("rebin_width_mV")
            or HISTOGRAM_BIN_MV
        )
        v_all = pd.to_numeric(stripped["Voltage"], errors="coerce").to_numpy()
        q_all = pd.to_numeric(stripped[qcol], errors="coerce").to_numpy()
        centres, y, hinfo = histogram_dqdv(
            v_all,
            q_all,
            bin_width_mV=float(bw),
            window=window,
            smooth_kernel=params.get("histogram_smooth_bins"),
            sign=dqdv_sign(step) if step is not None else 1.0,
        )
        if centres.size < 5:
            return None, {
                "n_cv": n_cv,
                "cv_method": how,
                "raw_n": raw_n,
                "n_oriented": 0,
                "dqdv_method": method,
                "note": "too few filled bins for a curve",
            }
        # A closure that rebuilds this curve with the bin EDGES shifted by a
        # fraction of a bin. Everything else is held: the same records, the
        # same width actually used, the same kernel, the same sign. Detection
        # uses it to ask whether a maximum is a property of the cell or of
        # where the edges happened to fall. Offsets are a fraction of the
        # width USED, not the width requested, because the width is widened
        # where the records are sparse and it is the used one that sets the
        # beat.
        _w_used = float(hinfo["bin_width_mV"])
        _kern = params.get("histogram_smooth_bins")
        _sign = dqdv_sign(step) if step is not None else 1.0

        def _rebin_at_phase(  # pylint: disable=too-many-arguments
            frac: float,
            _v: npt.NDArray[np.float64] = v_all,
            _q: npt.NDArray[np.float64] = q_all,
            _w: float = _w_used,
            _win: tuple[float, float] = window,
            _k: int | None = _kern,
            _s: float = _sign,
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            """
            Rebuild this half-cycle's curve with the bin grid offset by a fraction of a bin.

            ``phase=`` rather than a shifted window: see the note beside the grid anchor in `histogram_dqdv`. Shifting
            the window was undone by the visited-span clip on exactly the half-cycles this test matters for.

            Parameters
            ----------
            frac : float
                Offset as a fraction of the bin width used.
            _v : npt.NDArray[np.float64]
                Voltages, bound at definition.
            _q : npt.NDArray[np.float64]
                Capacities, bound at definition.
            _w : float
                Bin width used, bound at definition.
            _win : tuple[float, float]
                Voltage window, bound at definition.
            _k : int | None
                Smoothing kernel, bound at definition.
            _s : float
                Sign, bound at definition.

            Returns
            -------
            tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]
                Bin centres and dQ/dV.
            """
            c2, y2, _i2 = histogram_dqdv(
                _v,
                _q,
                bin_width_mV=_w,
                window=_win,
                smooth_kernel=_k,
                sign=_s,
                phase=float(frac),
            )
            return c2, y2

        return (
            {
                "voltage": centres,
                "dqdv_raw": y,
                "dqdv": y,
                "occupancy": hinfo.get("occupancy"),
                "rebin_at_phase": _rebin_at_phase,
            },
            {
                "n_cv": n_cv,
                "cv_method": how,
                "raw_n": raw_n,
                "n_spikes": 0,
                "n_oriented": 0,
                "smoothed": bool(HISTOGRAM_SMOOTH_KERNEL),
                "dqdv_method": method,
                "note": "",
                "bin_width_mV": hinfo["bin_width_mV"],
                "n_empty_bins": hinfo["n_empty"],
                "charge_outside_window": (
                    float(hinfo["charge_total"] - hinfo["charge_in_window"])
                    if np.isfinite(hinfo["charge_total"])
                    else np.nan
                ),
            },
        )

    # --- the derivative path -------------------------------------------
    # BEFORE the sort — see `orient_dqdv`. The sort is what turns a wobbling
    # plateau voltage into an inverted peak. The histogram path above needs
    # none of this, which is most of the argument for it.
    stripped, n_oriented = orient_dqdv(stripped, direction, capacity_col=capacity_col)

    # kind="mergesort" is a STABLE sort, and that is deliberate.
    #
    # 1.8.7 uses pandas' default quicksort, which is not stable, so where
    # several records share a voltage the order among them is decided by the
    # sort's internals. That is not a small population: P3 cell A cycle 1
    # charge has 483 tied voltages out of 1434, because the cycler records to
    # 0.1 mV and the cell sits on a plateau. Despiking and smoothing then run
    # over that arbitrary order, so 1.8.7's smoothed curve is not a
    # well-defined function of its input — reorder the rows and it changes.
    #
    # A stable sort ties-breaks by acquisition order, which is the order the
    # measurements were actually taken in. The result is reproducible under
    # any reordering of the input. This is the one place 1.9.0 knowingly
    # differs from 1.8.7, it is confined to half-cycles containing tied
    # voltages, and it is measured in tests/test_port_fidelity.py.
    d = stripped.sort_values("Voltage", kind="mergesort")
    lo, hi = window
    d = d[(d["Voltage"] >= lo) & (d["Voltage"] <= hi)]
    if len(d) < 5:
        return None, {
            "n_cv": n_cv,
            "cv_method": how,
            "raw_n": raw_n,
            "n_oriented": n_oriented,
            "dqdv_method": method,
            "note": "fewer than 5 points after trimming",
        }

    voltage = pd.to_numeric(d["Voltage"], errors="coerce").to_numpy(
        dtype=float, copy=True
    )
    dqdv_raw = pd.to_numeric(d["dQ/dV"], errors="coerce").to_numpy(
        dtype=float, copy=True
    )

    rebin = params.get("rebin_width_mV")
    if rebin:
        voltage, dqdv_raw = rebin_dqdv(voltage, dqdv_raw, bin_width_mV=rebin)

    work = pd.Series(dqdv_raw)
    n_spikes = 0
    if params.get("spike_removal"):
        work, n_spikes = remove_spikes(
            work,
            params.get("spike_window_size", 5),
            params.get("spike_threshold_multiplier", 3.0),
        )

    smoothed, was = smooth_dqdv(
        np.asarray(work.to_numpy(), dtype=np.float64),
        params.get("smoothing_window"),
        params.get("polyorder", 3),
    )
    second = params.get("second_smooth_window")
    if second:
        smoothed, _ = smooth_dqdv(smoothed, second, params.get("polyorder", 3))

    return (
        {"voltage": voltage, "dqdv_raw": dqdv_raw, "dqdv": smoothed},
        {
            "n_cv": n_cv,
            "cv_method": how,
            "raw_n": raw_n,
            "n_spikes": n_spikes,
            "n_oriented": n_oriented,
            "smoothed": bool(was),
            "dqdv_method": method,
            "note": "",
        },
    )


def half_cycle_report(  # pylint: disable=too-many-arguments
    dataset: Dataset,
    cycle: int,
    step: str,
    params: PreprocessParams,
    *,
    window: tuple[float, float] | None = None,
    voltage_trim_mV: float = 50,  # pylint: disable=invalid-name
) -> HalfCycleSignal:
    """
    Assemble a `HalfCycleSignal`: the curve, plus what was measured on it.

    ``window`` should be computed once with `voltage_window` and reused for every half-cycle — see that function for
    why. The reversals are read from the raw records before any processing.

    Parameters
    ----------
    dataset : Dataset
        The dataset the half-cycle belongs to.
    cycle : int
        Cycle number.
    step : str
        ``Charge`` or ``Discharge``.
    params : PreprocessParams
        Preprocessing parameters, as from `auto_preprocess_params` plus ``dqdv_method``.
    window : tuple[float, float] | None
        Dataset-wide voltage window; computed from ``dataset`` when None.
    voltage_trim_mV : float
        Trim used when ``window`` has to be computed.

    Returns
    -------
    HalfCycleSignal
        The half-cycle's curve and measurements; with empty arrays and a ``note`` when no curve could be made.
    """
    if window is None:
        window = voltage_window(dataset, voltage_trim_mV)
    df = dataset.half_cycle(cycle, step)
    direction = dataset.step_direction(cycle, step)
    cap_col = (
        "Charge_Capacity" if str(step).lower().startswith("c") else "Discharge_Capacity"
    )

    sig = HalfCycleSignal(
        cycle=int(cycle),
        step=str(step),
        direction=float(direction),
        capacity=dataset.capacity(cycle, step),
        n_records_raw=len(df),
    )
    sig.reversals = reversals(df, direction, capacity_col=cap_col)

    curve, info = preprocess_half_cycle(
        df, params, direction=direction, window=window, capacity_col=cap_col, step=step
    )
    sig.cv_points_removed = info["n_cv"]
    sig.cv_method = info["cv_method"]
    sig.n_oriented = int(info.get("n_oriented", 0))
    sig.note = info.get("note", "")
    if curve is not None:
        sig.voltage = curve["voltage"]
        sig.dqdv_raw = curve["dqdv_raw"]
        sig.dqdv = curve["dqdv"]
        sig.n_spikes = info["n_spikes"]
        sig.smoothed = info["smoothed"]
        _occ = curve.get("occupancy")
        if _occ is not None and len(_occ) == len(sig.voltage):
            sig.occupancy = np.asarray(_occ, float)
        sig.rebin_at_phase = curve.get("rebin_at_phase")
    sig.dqdv_method = info.get("dqdv_method", "")
    sig.bin_width_mV = float(info.get("bin_width_mV", float("nan")))
    sig.n_empty_bins = int(info.get("n_empty_bins", 0))
    sig.charge_outside_window = float(info.get("charge_outside_window", float("nan")))
    return sig
