"""
The cycle-integrity stage: where the charge went, where the cell stopped, and which half-cycles are not measurements.

This is the notebook's Cell 5 acting on a `Dataset` and the signals the preprocessing stage built from it. `run` bands
every half-cycle by the charge it could not account for, finds the last cycle before the cell stopped delivering (which
limits the FIT, not the plots), and asks how each half-cycle ENDED: one caught by the export mid-flight, or one that
stopped short on something other than voltage, is not a measurement and is omitted from the fit.

Notes
-----
Three independent checks, and the stage keeps them apart:

the curve
    Every contiguous run in which the potential moved against the applied current is classified by WHERE on the curve
    it sat — a plateau (real, intended charge), a constant-voltage hold (protocol), or neither (parasitic, a fault) —
    and measured against the half-cycle's own capacity.
the total
    A half-cycle above ``analyse.OVER_THEORETICAL_FRACTION`` x the theoretical capacity is condemned whatever the shape
    of its curve, because a curve cannot vouch for charge the material could not have held.
the ending
    A galvanostatic half-cycle terminates on voltage, so one that stopped short was either caught by the export
    (``in_progress``) or stopped on something else (``early_terminations``). Both are excluded from the fit and kept in
    every figure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd
from loguru import logger

from ratatosk import analyse

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from ratatosk.classes import Dataset
    from ratatosk.signal import HalfCycleSignal

__all__ = [
    "IntegrityResult",
    "fit_limit",
    "run",
    "termination_tolerance",
    "theoretical_capacity",
]


@dataclass
class IntegrityResult:  # pylint: disable=too-many-instance-attributes
    """
    Everything the cycle-integrity stage found for one dataset.

    Attributes
    ----------
    report : pd.DataFrame
        One row per half-cycle from `analyse.integrity_report`: its charges, band and the reason for it.
    band : Callable[[int, str], str]
        ``band(cycle, step)``, the lookup detection uses to choose a reference cycle.
    last_useful_cycle : int | None
        The last cycle before the cell stopped delivering; None if it never did.
    last_useful_reason : str
        Why.
    fit_limit : int | None
        The last cycle to fit: ``last_useful_cycle`` when fitting stops at death, otherwise None.
    termination : pd.DataFrame
        `analyse.termination_check`: how every half-cycle ended.
    in_progress : set[tuple[int, str]]
        The half-cycle the export caught mid-flight, if any.
    in_progress_reason : str
        Why.
    early_terminations : pd.DataFrame
        Half-cycles that stopped short of their cut-off without being caught by the export.
    not_measurements : set[tuple[int, str]]
        Everything the fit skips: ``in_progress`` and the early terminations.
    """

    report: pd.DataFrame
    band: Callable[[int, str], str]
    last_useful_cycle: int | None = None
    last_useful_reason: str = ""
    fit_limit: int | None = None
    termination: pd.DataFrame = field(default_factory=pd.DataFrame)
    in_progress: set[tuple[int, str]] = field(default_factory=set)
    in_progress_reason: str = ""
    early_terminations: pd.DataFrame = field(default_factory=pd.DataFrame)
    not_measurements: set[tuple[int, str]] = field(default_factory=set)


def theoretical_capacity(dataset: Dataset) -> float | None:
    """
    Read the theoretical capacity of a dataset's material.

    Parameters
    ----------
    dataset : Dataset
        The dataset.

    Returns
    -------
    float | None
        ``theoretical_capacity.mah_g`` in mAh/g, or None if it was not given. Anything that is not a positive number
        disables the over-theoretical test in `analyse.half_cycle_integrity`.
    """
    return dataset.theoretical_capacity.mah_g


def termination_tolerance(dataset: Dataset) -> float | None:
    """
    Read the tolerance a half-cycle may end short of its cut-off and still count as finished.

    Parameters
    ----------
    dataset : Dataset
        The dataset.

    Returns
    -------
    float | None
        ``parameters.termination.tol_mv`` in mV, or None (``analyse.TERMINATION_TOL_MV``) without parameters.
    """
    return (
        dataset.parameters.termination.tol_mv
        if dataset.parameters is not None
        else None
    )


def fit_limit(
    dataset: Dataset, capacities: Mapping[tuple[int, str], float]
) -> tuple[int | None, str, int | None]:
    """
    Find where the cell stopped delivering, and so the last cycle worth fitting.

    Parameters
    ----------
    dataset : Dataset
        The dataset; its ``dead_cell`` settings define death and ``stop_fitting_at_death`` whether it limits the fit.
    capacities : Mapping[tuple[int, str], float]
        Capacity in mAh/g of every half-cycle, keyed by ``(cycle, step)``.

    Returns
    -------
    last_useful_cycle : int | None
        The last cycle before the cell died; None if it never did.
    reason : str
        Why.
    limit : int | None
        The last cycle to fit; None to fit the whole record.
    """
    last, reason = analyse.last_useful_cycle(
        capacities,
        fraction=dataset.dead_cell.capacity_fraction,
        run=dataset.dead_cell.run,
    )
    # `is not None`, not truthiness: `last_useful_cycle` documents that a cell
    # dead from its first cycle returns that cycle rather than None.
    limit = last if dataset.stop_fitting_at_death else None
    n_cycles = max(c for c, _ in capacities)
    if limit is not None:
        logger.warning(
            f"[{dataset.name}] : fitting stops at cycle {limit} of {n_cycles} "
            f"({(1 - limit / n_cycles):.0%} of the record skipped) — {reason}"
        )
    elif last is not None:
        logger.warning(
            f"[{dataset.name}] : the cell died, and the whole record will be fitted anyway "
            f"(stop_fitting_at_death is False) — {reason}"
        )
    else:
        logger.info(
            f"[{dataset.name}] : the cell never stopped delivering — {reason}; fitting the whole record"
        )
    return last, reason, limit


def run(
    dataset: Dataset,
    signals: Mapping[tuple[int, str], HalfCycleSignal],
    window: tuple[float, float],
) -> IntegrityResult:
    """
    Run the cycle-integrity stage on one dataset.

    Bands every half-cycle, finds where the cell stopped delivering, and checks how every half-cycle ended; the
    termination check is done once and asked both questions. Reproduces the notebook's Cell 5.

    Parameters
    ----------
    dataset : Dataset
        The dataset.
    signals : Mapping[tuple[int, str], HalfCycleSignal]
        Every half-cycle's signal from the preprocessing stage, keyed by ``(cycle, step)``.
    window : tuple[float, float]
        The voltage window the signals were computed on.

    Returns
    -------
    IntegrityResult
        The integrity report and band lookup, the fit limit, and the half-cycles that are not measurements.
    """
    report, band = analyse.integrity_report(
        signals,
        window=window,
        filename=str(dataset.name),
        verbose=True,
        theoretical_mAh_g=theoretical_capacity(dataset),
    )
    capacities = {key: sig.capacity for key, sig in signals.items()}
    if not capacities:
        logger.warning(f"[{dataset.name}] : no half-cycles — nothing to judge")
        return IntegrityResult(report=report, band=band)
    last, reason, limit = fit_limit(dataset, capacities)

    tol_mv = termination_tolerance(dataset)
    checked = analyse.termination_check(dataset, tol_mv=tol_mv)
    in_progress, in_progress_reason = analyse.half_cycles_in_progress(
        dataset, tol_mv=tol_mv, checked=checked
    )
    if in_progress:
        logger.warning(
            f"[{dataset.name}] : the export caught a half-cycle mid-flight — {in_progress_reason}"
        )
    else:
        logger.info(f"[{dataset.name}] : {in_progress_reason}")
    early = analyse.early_terminations(dataset, tol_mv=tol_mv, checked=checked)
    if not early.empty:
        logger.warning(
            f"[{dataset.name}] : {len(early)} half-cycle(s) ended short of the cut-off WITHOUT being caught "
            "mid-export; they are excluded from the fit and the capacity tables and kept in every figure"
        )
    early_keys: set[tuple[int, str]] = (
        set()
        if early.empty
        else set(
            zip(
                early["cycle"].astype(int).tolist(),
                early["step"].astype(str).tolist(),
                strict=True,
            )
        )
    )
    not_measurements = set(in_progress) | early_keys
    return IntegrityResult(
        report=report,
        band=band,
        last_useful_cycle=last,
        last_useful_reason=reason,
        fit_limit=limit,
        termination=checked,
        in_progress=in_progress,
        in_progress_reason=in_progress_reason,
        early_terminations=early,
        not_measurements=not_measurements,
    )
