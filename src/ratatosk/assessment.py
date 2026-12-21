"""
The quality stage: whether the fitted answer means anything.

This is the notebook's Cell 10 acting on a `Dataset` and the results of the stages before it. `run` asks two questions
that are deliberately independent:

closure
    sum(component areas) / integral(dQ/dV) dV — do the fitted peaks account for the CURVE?
integral fidelity
    integral(dQ/dV) dV / the counter's capacity — does the curve account for the CELL?

Notes
-----
A dataset can pass one completely and fail the other. LTO scores 0.98-1.00 on closure and 0.58-0.68 on fidelity: the
fits are excellent descriptions of a curve that is missing 40% of the charge. Using the counter's capacity as closure's
denominator would have hidden that inside a fitting number.

THIS STAGE REFITS. Each sampled half-cycle is fitted once per baseline degree where there is a baseline to sweep, so the
sample is bounded (``quality.CLOSURE_SAMPLE_DEFAULT``); None measures every half-cycle. It is the last stage that fits,
so it releases the worker pool when it is done.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

from loguru import logger

from ratatosk import fitting, quality

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ratatosk.classes import Dataset
    from ratatosk.peak_fitting import FittingResult
    from ratatosk.signal import HalfCycleSignal

__all__ = [
    "AssessmentResult",
    "closure_sample",
    "fidelities",
    "run",
]


@dataclass
class AssessmentResult:
    """
    Everything the quality stage found for one dataset.

    Attributes
    ----------
    sampled : list[tuple[int, str]]
        The half-cycles whose closure was measured.
    closure : list[quality.ClosureInterval]
        Their closure intervals, in the order of the fit jobs.
    intervals : dict[tuple[int, str], tuple[float, float]]
        Each sampled half-cycle's closure interval as ``(lo, hi)``.
    unattributed : dict[tuple[int, str], float]
        The share of each sampled half-cycle's charge the model could not name. With no free background the interval
        is zero by construction, and this is what carries the duty of withholding a capacity share.
    fidelity : dict[tuple[int, str], float]
        The integral fidelity of every half-cycle with a curve.
    """

    sampled: list[tuple[int, str]] = field(default_factory=list)
    closure: list[quality.ClosureInterval] = field(default_factory=list)
    intervals: dict[tuple[int, str], tuple[float, float]] = field(default_factory=dict)
    unattributed: dict[tuple[int, str], float] = field(default_factory=dict)
    fidelity: dict[tuple[int, str], float] = field(default_factory=dict)


def closure_sample(
    jobs: Sequence[fitting.FitJob], n: int | None = quality.CLOSURE_SAMPLE_DEFAULT
) -> list[fitting.FitJob]:
    """
    Choose the fit jobs whose closure is measured.

    Parameters
    ----------
    jobs : Sequence[fitting.FitJob]
        The fitting stage's jobs.
    n : int | None
        How many, evenly spread (see ``quality.sample_half_cycles``); every job when None or zero.

    Returns
    -------
    list[fitting.FitJob]
        The jobs sampled, in their order.
    """
    if not n:
        return list(jobs)
    chosen = set(quality.sample_half_cycles([job[3] for job in jobs], n=n))
    return [job for job in jobs if job[3] in chosen]


def fidelities(
    signals: Mapping[tuple[int, str], HalfCycleSignal],
) -> dict[tuple[int, str], float]:
    """
    Measure the integral fidelity of every half-cycle with a curve.

    Parameters
    ----------
    signals : Mapping[tuple[int, str], HalfCycleSignal]
        Every half-cycle's signal.

    Returns
    -------
    dict[tuple[int, str], float]
        ``quality.integral_fidelity`` by half-cycle.
    """
    return {
        key: quality.integral_fidelity(sig.voltage, sig.dqdv, sig.capacity)
        for key, sig in signals.items()
        if sig.voltage.size
    }


def run(
    dataset: Dataset,
    signals: Mapping[tuple[int, str], HalfCycleSignal],
    fitted: FittingResult,
    *,
    sample: int | None = quality.CLOSURE_SAMPLE_DEFAULT,
    verbose: bool = True,
) -> AssessmentResult:
    """
    Run the quality stage on one dataset.

    Reproduces the notebook's Cell 10: the closure interval of an even sample of the fitted half-cycles, the integral
    fidelity of every half-cycle, and the report of each. A dataset that was not decomposed has no closure to measure,
    and its fidelity is still reported.

    Parameters
    ----------
    dataset : Dataset
        The dataset, to label the messages.
    signals : Mapping[tuple[int, str], HalfCycleSignal]
        Every half-cycle's signal from the preprocessing stage.
    fitted : FittingResult
        The fitting stage's result: its jobs are what is refitted.
    sample : int | None
        Half-cycles to measure the closure of; every one when None.
    verbose : bool
        Whether to report the sample and both measurements.

    Returns
    -------
    AssessmentResult
        The closure intervals and the integral fidelity.
    """
    name = str(dataset.name)
    batch = closure_sample(fitted.jobs, sample)
    if verbose and batch:
        n_degrees = len(quality.degrees_for(batch[0][2]))
        what = (
            f"half-cycles x {n_degrees} baseline degrees = {len(batch) * n_degrees} fits"
            if n_degrees > 1
            else "half-cycles, one fit each — no free background to sweep"
        )
        logger.info(
            f"[{name}] : closure sample {len(batch)} of {len(fitted.jobs)} {what}"
        )
    closure = quality.assess_closure(batch, verbose=verbose)
    fidelity = fidelities(signals)
    if verbose:
        logger.info(f"[{name}] :\n{quality.describe_partition(closure)}")
        logger.info(f"[{name}] :\n{quality.describe_fidelity(fidelity)}")
    fitting.release_workers()
    result = AssessmentResult(
        sampled=[job[3] for job in batch], closure=closure, fidelity=fidelity
    )
    for interval in closure:
        key = cast("tuple[int, str]", interval["key"])
        result.intervals[key] = (interval["lo"], interval["hi"])
        result.unattributed[key] = interval.get("unattributed", float("nan"))
    return result
