"""
The peak-detection stage: every half-cycle's features, and the reference cycle that defines them.

This is the notebook's Cell 8 acting on a `Dataset`, the signals the preprocessing stage built from it and the verdicts
of the integrity stage. `run` builds the detection parameters from the measured profile and the operator's overrides,
reads the coulombic efficiency per cycle so the reference cycle can be taken after formation, and calls
`detect.detect_all` with the integrity band as the check on every candidate reference.

Notes
-----
THE REFERENCE CYCLE IS CHOSEN UNLESS THE OPERATOR CHOSE IT. ``reference_cycle`` is an explicit choice only when it
differs from its default, as every other knob is; a default is not a decision, and passing it on would switch off the
selector on every run.

THE EFFICIENCY LEAVES OUT WHAT IS NOT A MEASUREMENT. An unfinished final cycle reads as CE 52% and would drag the
median that formation is judged against, so the half-cycles the integrity stage set aside are dropped from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from loguru import logger

from ratatosk import cycling, detect

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from ratatosk.classes import Dataset
    from ratatosk.integrity import IntegrityResult
    from ratatosk.preprocess import PreprocessResult

__all__ = [
    "DETECTION_DEFAULTS",
    "DetectionResult",
    "coulombic_efficiencies",
    "detect_spec",
    "operator_overrides",
    "reference_cycle",
    "run",
]

DETECTION_DEFAULTS: dict[str, object] = {
    "peak_min_distance_mV": "auto",
    "peak_prominence_fraction": 0.05,
    "peak_min_width_mV": 5,
    "edge_exclusion_mV": 50,
    "shoulder_detection": True,
    "reference_cycle": 2,
}
"""
The value each detection knob takes when nobody asked for anything.

A knob equal to its default was not set by the operator, so it is not an override; ``"auto"`` means "let the profile
decide". These are the notebook's ``params.ANALYSIS_DEFAULTS`` for the detection keys and the reference cycle.
"""

_SPEC_ARGUMENT = {
    "peak_min_distance_mV": "min_distance_mV",
    "peak_prominence_fraction": "prominence_fraction",
    "peak_min_width_mV": "min_width_mV",
    "edge_exclusion_mV": "edge_exclusion_mV",
    "shoulder_detection": "shoulder_detection",
}


@dataclass
class DetectionResult:
    """
    Everything the peak-detection stage produced for one dataset.

    Attributes
    ----------
    detection : detect.Detection
        Every half-cycle's peaks, the reference cycle, why, and how sound the choice is.
    spec : detect.DetectSpec
        The parameters detection ran with.
    overrides : dict[str, object]
        The detection knobs the operator set, keyed as in ``DETECTION_DEFAULTS``.
    efficiency : dict[int, float]
        Coulombic efficiency in percent by cycle, as the reference cycle was chosen with.
    """

    detection: detect.Detection
    spec: detect.DetectSpec
    overrides: dict[str, object] = field(default_factory=dict)
    efficiency: dict[int, float] = field(default_factory=dict)


def operator_overrides(dataset: Dataset) -> dict[str, object]:
    """
    Collect the detection knobs the operator set explicitly for this dataset.

    The peak knobs are read from the dataset's ``peak`` section and ``edge_exclusion_mv``; the shoulder switch and the
    reference cycle from its parameters.

    Parameters
    ----------
    dataset : Dataset
        The dataset.

    Returns
    -------
    dict[str, object]
        The values that are neither None, ``"auto"`` nor equal to their default, keyed as in ``DETECTION_DEFAULTS``.
    """
    parameters = dataset.parameters
    values: dict[str, object] = {
        "peak_min_distance_mV": dataset.peak.min_distance_mv,
        "peak_prominence_fraction": dataset.peak.prominence_fraction,
        "peak_min_width_mV": dataset.peak.min_width_mvv,
        "edge_exclusion_mV": dataset.edge_exclusion_mv,
        "shoulder_detection": (
            parameters.shoulder_detection if parameters is not None else None
        ),
        "reference_cycle": (
            parameters.reference_cycle if parameters is not None else None
        ),
    }
    out: dict[str, object] = {}
    for key, default in DETECTION_DEFAULTS.items():
        value = values[key]
        if value is None or str(value).lower() == "auto" or value == default:
            continue
        out[key] = value
    return out


def detect_spec(
    profile: Mapping[str, object], overrides: Mapping[str, object]
) -> detect.DetectSpec:
    """
    Build the detection parameters from the measured profile and the operator's overrides.

    Parameters
    ----------
    profile : Mapping[str, object]
        The profile classification from the preprocessing stage.
    overrides : Mapping[str, object]
        The operator's detection knobs, from `operator_overrides`; ``reference_cycle`` is not a detection parameter
        and is ignored here.

    Returns
    -------
    detect.DetectSpec
        The profile's parameters with the operator's in their place.
    """
    arguments: dict[str, Any] = {
        argument: overrides.get(key) for key, argument in _SPEC_ARGUMENT.items()
    }
    return detect.detect_spec_for_profile(profile, **arguments)


def reference_cycle(overrides: Mapping[str, object]) -> int | None:
    """
    Read the operator's choice of reference cycle.

    Parameters
    ----------
    overrides : Mapping[str, object]
        The operator's knobs, from `operator_overrides`.

    Returns
    -------
    int | None
        The cycle the operator chose, or None to let detection choose.
    """
    chosen = overrides.get("reference_cycle")
    return None if chosen is None else int(str(chosen))


def coulombic_efficiencies(
    dataset: Dataset, not_measurements: Iterable[tuple[int, str]]
) -> dict[int, float]:
    """
    Calculate the coulombic efficiency of each cycle the reference cycle is chosen from.

    Parameters
    ----------
    dataset : Dataset
        The dataset.
    not_measurements : Iterable[tuple[int, str]]
        Half-cycles the integrity stage set aside; any cycle with one is left out.

    Returns
    -------
    dict[int, float]
        CE in percent by cycle, for every cycle with a finite CE and no half-cycle set aside.
    """
    table = cycling.delivered_capacity(dataset.df)
    ce = cycling.coulombic_efficiency(
        table["Discharge_mAh_g"], table["Charge_mAh_g"]
    ).to_numpy(float)
    skipped = {int(cycle) for cycle, _ in not_measurements}
    return {
        int(cycle): float(value)
        for cycle, value in zip(table["Cycle"], ce, strict=True)
        if int(cycle) not in skipped and np.isfinite(value)
    }


def run(
    dataset: Dataset,
    preprocessed: PreprocessResult,
    checked: IntegrityResult,
    *,
    verbose: bool = True,
) -> DetectionResult:
    """
    Run the peak-detection stage on one dataset.

    Reproduces the notebook's Cell 8: the profile's detection parameters with the operator's overrides, the efficiency
    per cycle to find the end of formation, and detection across every half-cycle with the integrity band judging the
    reference cycle.

    Parameters
    ----------
    dataset : Dataset
        The dataset.
    preprocessed : PreprocessResult
        The preprocessing stage's result: the profile and every half-cycle's signal.
    checked : IntegrityResult
        The integrity stage's result: the band of every half-cycle and those that are not measurements.
    verbose : bool
        Whether detection logs what it dropped, seeded and chose, and its summary.

    Returns
    -------
    DetectionResult
        The detection, the parameters it ran with, the overrides and the efficiency.
    """
    overrides = operator_overrides(dataset)
    if overrides:
        logger.info(
            f"[{dataset.name}] : detection overrides: "
            + ", ".join(f"{k}={v}" for k, v in overrides.items())
        )
    spec = detect_spec(preprocessed.profile, overrides)
    efficiency = coulombic_efficiencies(dataset, checked.not_measurements)
    detection = detect.detect_all(
        preprocessed.signals,
        name=str(dataset.name),
        spec=spec,
        reference_cycle=reference_cycle(overrides),
        integrity=checked.band,
        efficiency=efficiency,
        verbose=verbose,
    )
    return DetectionResult(
        detection=detection, spec=spec, overrides=overrides, efficiency=efficiency
    )
