"""
The preprocessing stage: one dataset's records to a dQ/dV curve per half-cycle.

This is the notebook's Cell 4 (Q, V, I, t -> dQ/dV) acting on a `Dataset`. `run` classifies the dataset's profile,
chooses the preprocessing parameters from it and the operator's overrides, builds every half-cycle's curve on one
dataset-wide voltage window, measures how well each curve reconstructs the voltage, and (only when asked) trims the
cut-off approach.

Notes
-----
The preprocessing is chosen from the SHAPE of each dataset's own dQ/dV. The profile class is the only decision this
stage makes, and it sets the smoothing, the bin width, and downstream the baseline degree and the sigma bounds.

WHICH KNOBS APPLY DEPENDS ON THE PATH. The histogram reads ``histogram_bin_mV`` and ``histogram_smooth_bins``; the
derivative reads the Savitzky-Golay, spike-removal and rebin knobs. An override for the path that is not running
changes nothing, so it is reported as ignored rather than echoed back as though it had been applied.

The reconstruction is measured BEFORE any terminal trim, as the notebook does: a derivative is reversible, so the
cumulative integral of dQ/dV against V should reproduce the (Q, V) curve it came from, and that is the objective test of
a dQ/dV computation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import pandas as pd
from loguru import logger

from ratatosk import quality, signal

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ratatosk.classes import Dataset

__all__ = [
    "KEYS_BY_DQDV_METHOD",
    "PREPROCESS_DEFAULTS",
    "PreprocessResult",
    "half_cycle_signals",
    "operator_overrides",
    "preprocess_parameters",
    "run",
    "voltage_reconstructions",
]

PREPROCESS_DEFAULTS: dict[str, object] = {
    "smoothing_window": "auto",
    "polyorder": 3,
    "spike_removal": "auto",
    "spike_window_size": 5,
    "spike_threshold_multiplier": "auto",
    "rebin_width_mV": "auto",
    "second_smooth_window": "auto",
    "histogram_bin_mV": "auto",
    "histogram_smooth_bins": "auto",
}
"""
The value each preprocessing knob takes when nobody asked for anything.

A knob equal to its default was not set by the operator, so it is not an override; ``"auto"`` means "let the profile
decide". These are the notebook's ``params.ANALYSIS_DEFAULTS`` for the preprocessing keys.
"""

KEYS_BY_DQDV_METHOD: dict[str, tuple[str, ...]] = {
    "derivative": (
        "smoothing_window",
        "polyorder",
        "spike_removal",
        "spike_window_size",
        "spike_threshold_multiplier",
        "rebin_width_mV",
        "second_smooth_window",
    ),
    "histogram": ("histogram_bin_mV", "histogram_smooth_bins"),
}
"""Which dQ/dV path reads each preprocessing knob."""


@dataclass
class PreprocessResult:
    """
    Everything the preprocessing stage produced for one dataset.

    Attributes
    ----------
    profile : signal.DqDvProfile
        The measured profile classification.
    params : signal.PreprocessParams
        The parameters every half-cycle was processed with.
    overrides_ignored : dict[str, object]
        Operator overrides that belong to the dQ/dV path that did not run.
    window : tuple[float, float]
        The dataset-wide voltage window every curve was computed on.
    signals : dict[tuple[int, str], signal.HalfCycleSignal]
        Each half-cycle's curve and measurements, keyed by ``(cycle, step)``, after any terminal trim.
    reconstruction : list[dict[str, float]]
        How well each half-cycle's curve reconstructs its voltage curve, from `quality.voltage_reconstruction`, measured
        before any terminal trim.
    trims : dict[str, tuple[float, float]]
        The ``(low, high)`` span in V trimmed off each step; empty when no trim was applied.
    """

    profile: signal.DqDvProfile
    params: signal.PreprocessParams
    overrides_ignored: dict[str, object]
    window: tuple[float, float]
    signals: dict[tuple[int, str], signal.HalfCycleSignal]
    reconstruction: list[dict[str, float]] = field(default_factory=list)
    trims: dict[str, tuple[float, float]] = field(default_factory=dict)


def _explicit(values: Mapping[str, object]) -> dict[str, object]:
    """
    Keep only the knobs the operator actually set.

    Parameters
    ----------
    values : Mapping[str, object]
        Knob values keyed by the names in ``PREPROCESS_DEFAULTS``.

    Returns
    -------
    dict[str, object]
        The values that are neither None, ``"auto"`` nor equal to their default.
    """
    out: dict[str, object] = {}
    for key, default in PREPROCESS_DEFAULTS.items():
        value = values.get(key, default)
        if value is None or str(value).lower() == "auto" or value == default:
            continue
        out[key] = value
    return out


def operator_overrides(dataset: Dataset) -> dict[str, object]:
    """
    Collect the preprocessing knobs the operator set explicitly for this dataset.

    The derivative knobs are read from the dataset (``smoothing_window``, ``polyorder``, ``spike``, ``rebin_width_mv``
    and ``second_smooth_window``); the histogram knobs from its parameters' ``figure`` section.

    Parameters
    ----------
    dataset : Dataset
        The dataset.

    Returns
    -------
    dict[str, object]
        The overrides to merge over `signal.auto_preprocess_params`, keyed as in ``PREPROCESS_DEFAULTS``.
    """
    figure = dataset.parameters.figure if dataset.parameters is not None else None
    return _explicit(
        {
            "smoothing_window": dataset.smoothing_window,
            "polyorder": dataset.polyorder,
            "spike_removal": dataset.spike.removal,
            "spike_window_size": dataset.spike.window_size,
            "spike_threshold_multiplier": dataset.spike.threshold_multiplier,
            "rebin_width_mV": dataset.rebin_width_mv,
            "second_smooth_window": dataset.second_smooth_window,
            "histogram_bin_mV": (
                figure.histogram_bin_mv if figure is not None else None
            ),
            "histogram_smooth_bins": (
                figure.histogram_smooth_bins if figure is not None else None
            ),
        }
    )


def preprocess_parameters(
    dataset: Dataset, profile: Mapping[str, object]
) -> tuple[signal.PreprocessParams, dict[str, object]]:
    """
    Choose the preprocessing parameters for a dataset from its profile and the operator's overrides.

    The automatic parameters for the profile come first, the operator's overrides for the path that is running are
    merged over them, then the path itself; a dataset-wide ``dqdv.bin_mv`` sets the histogram bin width last.

    Parameters
    ----------
    dataset : Dataset
        The dataset; ``dqdv.computation`` selects the path.
    profile : Mapping[str, object]
        Its profile, from `signal.classify_dqdv_profile`.

    Returns
    -------
    params : signal.PreprocessParams
        The parameters to process every half-cycle with.
    ignored : dict[str, object]
        Overrides that belong to the other path and were not applied.

    Raises
    ------
    ValueError
        If ``dqdv.computation`` is not one of ``signal.DQDV_METHODS``.
    """
    method = str(dataset.dqdv.computation).lower()
    if method not in signal.DQDV_METHODS:
        msg = f"{dataset.name}: dqdv.computation must be one of {signal.DQDV_METHODS}, not {method!r}"
        raise ValueError(msg)
    overrides = operator_overrides(dataset)
    mine = set(KEYS_BY_DQDV_METHOD[method])
    used = {k: v for k, v in overrides.items() if k in mine}
    ignored = {k: v for k, v in overrides.items() if k not in mine}
    params: dict[str, Any] = {
        **signal.auto_preprocess_params(profile),
        **overrides,
        "dqdv_method": method,
    }
    if dataset.dqdv.bin_mv is not None:  # None = let the profile choose
        params["histogram_bin_mV"] = dataset.dqdv.bin_mv
    if used:
        logger.info(
            f"[{dataset.name}] : operator overrides {', '.join(f'{k}={v}' for k, v in sorted(used.items()))}"
        )
    if ignored:
        other = "derivative" if method == "histogram" else "histogram"
        logger.warning(
            f"[{dataset.name}] : {len(ignored)} override(s) belong to the {other} path and do nothing here: "
            + ", ".join(f"{k}={v}" for k, v in sorted(ignored.items()))
        )
    return cast("signal.PreprocessParams", params), ignored


def half_cycle_signals(
    dataset: Dataset, params: signal.PreprocessParams, window: tuple[float, float]
) -> dict[tuple[int, str], signal.HalfCycleSignal]:
    """
    Build every half-cycle's curve on one voltage window.

    Parameters
    ----------
    dataset : Dataset
        The dataset.
    params : signal.PreprocessParams
        Preprocessing parameters, including ``dqdv_method``.
    window : tuple[float, float]
        The dataset-wide voltage window from `signal.voltage_window`.

    Returns
    -------
    dict[tuple[int, str], signal.HalfCycleSignal]
        One signal per half-cycle, keyed by ``(cycle, step)`` in the dataset's order.
    """
    # pylint: disable-next=protected-access
    keys = list(dataset._half_cycle_keys_fn())
    return {
        (cycle, step): signal.half_cycle_report(
            dataset, cycle, step, params, window=window
        )
        for cycle, step in keys
    }


def voltage_reconstructions(
    dataset: Dataset, signals: Mapping[tuple[int, str], signal.HalfCycleSignal]
) -> list[dict[str, float]]:
    """
    Measure how well each half-cycle's curve gives its voltage curve back.

    Parameters
    ----------
    dataset : Dataset
        The dataset the signals were built from.
    signals : Mapping[tuple[int, str], signal.HalfCycleSignal]
        The signals, keyed by ``(cycle, step)``.

    Returns
    -------
    list[dict[str, float]]
        `quality.voltage_reconstruction` for each half-cycle that has a curve and a capacity column, in order.
    """
    out: list[dict[str, float]] = []
    for (cycle, step), sig in signals.items():
        if not sig.voltage.size:
            continue
        # Dataset exposes its half-cycle frames only as a private bound function.
        # pylint: disable-next=protected-access
        half_cycle = dataset._extract_cycle_step_fn(cycle, step)
        q_col = (
            "Charge_Capacity"
            if str(step).lower().startswith("c")
            else "Discharge_Capacity"
        )
        if q_col not in half_cycle.columns:
            continue
        out.append(
            quality.voltage_reconstruction(
                sig.voltage,
                sig.dqdv,
                pd.to_numeric(half_cycle[q_col], errors="coerce").to_numpy(),
                pd.to_numeric(half_cycle["Voltage"], errors="coerce").to_numpy(),
            )
        )
    return out


def run(dataset: Dataset) -> PreprocessResult:
    """
    Run the preprocessing stage on one dataset.

    Classifies the profile, chooses the parameters, takes the voltage window once for the whole dataset, builds every
    half-cycle's curve, measures each curve's voltage reconstruction and, if ``terminal_trim.run`` is set, trims the
    cut-off approach. Reproduces the notebook's Cell 4.

    Parameters
    ----------
    dataset : Dataset
        The dataset to preprocess.

    Returns
    -------
    PreprocessResult
        The profile, parameters, window, signals, reconstruction and any trims.
    """
    profile = signal.classify_dqdv_profile(dataset.df, filename=str(dataset.name))
    logger.info(
        f"[{dataset.name}] : profile {profile['class']} — {profile['description']}"
    )
    params, ignored = preprocess_parameters(dataset, profile)
    window = signal.voltage_window(dataset)
    signals = half_cycle_signals(dataset, params, window)
    n_curve = sum(1 for sig in signals.values() if sig.voltage.size)
    logger.info(
        f"[{dataset.name}] : {n_curve} of {len(signals)} half-cycles have a curve; "
        f"axis {window[0]:.4f}-{window[1]:.4f} V, {params['dqdv_method']} path"
    )
    reconstruction = voltage_reconstructions(dataset, signals)

    trims: dict[str, tuple[float, float]] = {}
    if dataset.terminal_trim.run and signals:
        trims = signal.trim_terminals(
            signals,
            terminal_trim_fixed_mv=dataset.terminal_trim.fixed_mv,
            factor=dataset.terminal_trim.factor,
            max_fraction=dataset.terminal_trim.max_fraction,
            band_mV=dataset.terminal_trim.band_mv,
        )
        for step, (low, high) in sorted(trims.items()):
            if max(low, high) > 0:
                end = "top" if high > low else "bottom"
                logger.info(
                    f"[{dataset.name}] : {step.lower()} cut-off trimmed {1000 * max(low, high):.0f} mV off the {end}"
                )

    if params["dqdv_method"] == "derivative":
        oriented = {
            key: sig.n_oriented for key, sig in signals.items() if sig.n_oriented
        }
        if oriented:
            worst = max(oriented, key=lambda key: oriented[key])
            logger.info(
                f"[{dataset.name}] : plateau sign corrected {sum(oriented.values())} record(s) across "
                f"{len(oriented)} half-cycle(s); most in cycle {worst[0]} {worst[1]} ({oriented[worst]})"
            )
    return PreprocessResult(
        profile=profile,
        params=params,
        overrides_ignored=ignored,
        window=window,
        signals=signals,
        reconstruction=reconstruction,
        trims=trims,
    )
