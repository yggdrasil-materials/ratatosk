"""
The tracking stage: from independent per-cycle fits to statements about the cell.

This is the notebook's Cell 11 acting on a `Dataset` and the results of the stages before it. `run` builds the long
component table, joins it into peak histories against the reference cycle, then asks what those histories may be
used for:

integral fidelity
    a peak area is only a capacity where the curve accounts for the cell's charge
area growth
    no peak may grow by more than the cell's own capacity retention allows
redox pairs
    each charge peak's discharge partner, and how far apart they move
capacity attribution
    each peak's share of a fixed reference total, withheld where it is not a measurement
coherence
    whether each peak moves like a redox feature or like a fitting artefact

Notes
-----
Nothing here refits. Every flag marks rather than deletes: the components stay in the table, in the histories and in
every figure, and the one ``reliable`` column the headline trends read is what excludes them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from loguru import logger

from ratatosk import analyse, cycling

if TYPE_CHECKING:
    from ratatosk.assessment import AssessmentResult
    from ratatosk.classes import Dataset
    from ratatosk.detect import Detection
    from ratatosk.integrity import IntegrityResult
    from ratatosk.peak_fitting import FittingResult
    from ratatosk.preprocess import PreprocessResult

__all__ = [
    "TrackingResult",
    "cycle_table",
    "rate_protocol",
    "run",
    "tables",
    "tolerance_mv",
]


@dataclass
class TrackingResult:  # pylint: disable=too-many-instance-attributes
    """
    Everything the tracking stage found for one dataset.

    Attributes
    ----------
    parameters : pd.DataFrame
        One row per fitted component with every reliability flag; see ``analyse.parameters_frame``.
    tracking : analyse.Tracking
        The peak histories and their summary.
    retention_pct : float
        The cell's discharge-capacity retention from the reference cycle; NaN when the cycling table cannot answer.
    low_fidelity : list[str]
        Peaks whose area trend is not a capacity trend, because the curve does not account for the cell's charge.
    area_growth : list[str]
        Peaks whose area grew by more than the cell's capacity allows.
    delta_v : analyse.DeltaV
        The redox couples and their polarisation.
    attribution : dict[str, pd.DataFrame]
        Each step's capacity attribution.
    coherence : pd.DataFrame
        The coherence audit, one row per reference peak.
    rate_protocol : dict[str, Any]
        The rates the cell was cycled at, from ``cycling.rate_protocol``.
    """

    parameters: pd.DataFrame = field(default_factory=pd.DataFrame)
    tracking: analyse.Tracking = field(
        default_factory=lambda: analyse.Tracking(name="")
    )
    retention_pct: float = float("nan")
    low_fidelity: list[str] = field(default_factory=list)
    area_growth: list[str] = field(default_factory=list)
    delta_v: analyse.DeltaV = field(default_factory=lambda: analyse.DeltaV(name=""))
    attribution: dict[str, pd.DataFrame] = field(default_factory=dict)
    coherence: pd.DataFrame = field(default_factory=pd.DataFrame)
    rate_protocol: dict[str, Any] = field(default_factory=dict)


def cycle_table(dataset: Dataset) -> pd.DataFrame:
    """
    Build what tracking reads of the cycling table: delivered capacity per cycle and which cycles are incomplete.

    Parameters
    ----------
    dataset : Dataset
        The dataset.

    Returns
    -------
    pd.DataFrame
        ``Cycle``, ``Charge_mAh_g``, ``Discharge_mAh_g`` and ``Incomplete`` (a discharge missing or not positive).
    """
    table = cycling.delivered_capacity(dataset.df)
    discharge = pd.to_numeric(table["Discharge_mAh_g"], errors="coerce")
    table["Incomplete"] = (discharge.isna() | (discharge <= 0.0)).to_numpy()
    return table


def rate_protocol(dataset: Dataset) -> dict[str, Any]:
    """
    Read the rates the cell was cycled at from its current, not from the cycler header.

    Parameters
    ----------
    dataset : Dataset
        The dataset, with its active mass and theoretical capacity.

    Returns
    -------
    dict[str, Any]
        ``cycling.rate_protocol``'s description: its rate blocks, the cycles between them and whether there is more
        than one. Without an active mass the blocks carry no C-rate.
    """
    mass = dataset.active.material_mass_mg if dataset.active is not None else None
    return cycling.rate_protocol(
        dataset.df,
        {
            "active_material_mass_mg": mass,
            "theoretical_capacity_mAh_g": dataset.theoretical_capacity.mah_g,
        },
    )


def tolerance_mv(dataset: Dataset) -> float:
    """
    Read the peak-tracking window configured for this dataset.

    As in the notebook, the window is an operator override: a configured value equal to the default is the default
    itself, ``analyse.TRACKING_TOLERANCE_MV``.

    Parameters
    ----------
    dataset : Dataset
        The dataset.

    Returns
    -------
    float
        Its ``tracking_tolerance_mv``, in mV; the default without parameters.
    """
    default = analyse.TRACKING_TOLERANCE_MV
    if (
        dataset.parameters is None
        or dataset.parameters.tracking_tolerance_mv == default
    ):
        return default
    return float(dataset.parameters.tracking_tolerance_mv)


def run(  # pylint: disable=too-many-arguments
    dataset: Dataset,
    preprocessed: PreprocessResult,
    checked: IntegrityResult,
    detection: Detection,
    fitted: FittingResult,
    assessed: AssessmentResult,
    *,
    verbose: bool = True,
) -> TrackingResult:
    """
    Run the tracking stage on one dataset.

    Reproduces the notebook's Cell 11: the component table, peak tracking against the reference cycle, the integral
    fidelity and area-growth flags, the redox pairs, capacity attribution and the coherence audit. A dataset that was
    not decomposed has no components, and only its rate protocol and retention are reported.

    Parameters
    ----------
    dataset : Dataset
        The dataset.
    preprocessed : PreprocessResult
        The preprocessing stage's result, for the profile class.
    checked : IntegrityResult
        The integrity stage's result: components of ANOMALOUS half-cycles are not evidence.
    detection : Detection
        The detection the fits were seeded from, with the reference cycle and its peaks.
    fitted : FittingResult
        The fitting stage's result.
    assessed : AssessmentResult
        The quality stage's result: closure intervals, unattributed charge and integral fidelity.
    verbose : bool
        Whether to report each step.

    Returns
    -------
    TrackingResult
        The tables, histories and flags.
    """
    name = str(dataset.name)
    result = TrackingResult(rate_protocol=rate_protocol(dataset))
    result.retention_pct = analyse.capacity_retention_pct(
        cycle_table(dataset), detection.reference_cycle
    )
    result.parameters = analyse.parameters_frame(
        fitted.results, detection, name=name, integrity=checked.report
    )
    if result.parameters.empty:
        if verbose:
            logger.info(f"[{name}] : no fitted components, so no peaks to track")
        result.tracking = analyse.Tracking(
            name=name, reference_cycle=detection.reference_cycle
        )
        result.delta_v = analyse.DeltaV(name=name)
        return result
    result.tracking = analyse.track_peaks(
        result.parameters, detection, tolerance_mV=tolerance_mv(dataset), verbose=False
    )
    result.low_fidelity = analyse.flag_low_fidelity(result.tracking, assessed.fidelity)
    result.area_growth = analyse.flag_area_growth(result.tracking, result.retention_pct)
    if verbose:
        logger.info(f"[{name}] : peak tracking\n{result.tracking.summary_text()}")
    result.delta_v = analyse.delta_v(
        result.tracking,
        is_anode=dataset.labels_swapped,
        first_cycle=detection.reference_cycle,
        verbose=verbose,
    )
    result.attribution = analyse.capacity_attribution(
        result.tracking,
        closure_intervals=assessed.intervals,
        unattributed=assessed.unattributed,
        verbose=verbose,
    )
    result.coherence = analyse.coherence_audit(
        result.parameters,
        detection,
        profile=str(preprocessed.profile["class"]),
        verbose=verbose,
        rate_protocol=result.rate_protocol,
    )
    return result


def tables(
    result: TrackingResult, assessed: AssessmentResult
) -> dict[str, pd.DataFrame]:
    """
    Build the tables the notebook's Cell 13 exports: everything that exists only because the peaks were fitted.

    ``closure_interval_width`` is NaN wherever the closure interval was NOT MEASURED — the quality stage samples
    half-cycles rather than measuring all of them — and ``closure_interval_measured`` beside it says which, so a blank
    reads as "not sampled", not "the fit failed".

    Parameters
    ----------
    result : TrackingResult
        The tracking stage's result.
    assessed : AssessmentResult
        The quality stage's result, for the closure intervals and integral fidelity of each half-cycle.

    Returns
    -------
    dict[str, pd.DataFrame]
        By file suffix: ``fitted_parameters``, ``tracked_peaks``, ``tracked_peaks_summary`` (one row per peak, its key
        in ``peak``), ``delta_v`` where there are couples, ``capacity_attribution_{step}`` per step, and
        ``fit_coherence``. Empty when nothing was fitted.
    """
    if result.parameters.empty:
        return {}
    keys = list(zip(result.parameters["cycle"], result.parameters["step"], strict=True))
    intervals = assessed.intervals
    parameters = result.parameters.copy()
    parameters["closure_interval_width"] = [
        (intervals[key][1] - intervals[key][0]) if key in intervals else np.nan
        for key in keys
    ]
    parameters["closure_interval_measured"] = [key in intervals for key in keys]
    parameters["integral_fidelity"] = [
        assessed.fidelity.get(key, np.nan) for key in keys
    ]
    summary = pd.DataFrame(result.tracking.summary).T
    summary.index.name = "peak"
    out = {
        "fitted_parameters": parameters,
        "tracked_peaks": result.tracking.tracked_df,
        "tracked_peaks_summary": summary.reset_index(),
    }
    if not result.delta_v.df.empty:
        out["delta_v"] = result.delta_v.df
    for step, attribution in result.attribution.items():
        out[f"capacity_attribution_{step}"] = attribution
    out["fit_coherence"] = result.coherence
    return out
