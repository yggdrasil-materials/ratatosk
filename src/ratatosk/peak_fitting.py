"""
The multi-peak fitting stage: every half-cycle decomposed into peaks and bands, as the mechanism allows.

This is the notebook's Cell 9 acting on a `Dataset` and the results of the stages before it. `run` first asks of the
reference cycle alone whether there is anything here to decompose, and what mechanism produced the curve; then finds,
once for the dataset, the regions where the peaks fall short; measures the peak shape once; and fits every half-cycle
with that shape held.

Notes
-----
STAGE 0 IS ASKED OF THE REFERENCE CYCLE ONLY. Six fits, against about six hundred: a curve with no resolved peaks does
not become decomposable because the optimiser tries harder. A dataset the reference says is not resolvable is still
fitted while ``fit_unresolved`` is set (the default), and its verdict travels with the result.

THE MECHANISM CHOOSES THE MODEL, not the shape class. A two-phase transition and a series of transitions both want
pseudo-Voigts; a solid solution wants bands; NMC-like data wants both, because a transition sits on the envelope.

ONE MATERIAL, ONE MODEL. The notebook reconciles the mechanism and the band regions across the replicates of a
material; this stage runs on one dataset, so the reconciliation is taken over that dataset alone, labelled by its
composition, and changes nothing.

Not fitted: half-cycles past the last cycle worth fitting, half-cycles the integrity stage set aside, and half-cycles
with no curve or no detected peaks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loguru import logger

from ratatosk import fitting, quality
from ratatosk.style import bullet, verdict

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from ratatosk.classes import Dataset
    from ratatosk.detect import Detection
    from ratatosk.integrity import IntegrityResult
    from ratatosk.preprocess import PreprocessResult
    from ratatosk.signal import HalfCycleSignal

__all__ = [
    "FittingResult",
    "fit_jobs",
    "reference_jobs",
    "resolvability",
    "run",
]


@dataclass
class FittingResult:
    """
    Everything the multi-peak fitting stage produced for one dataset.

    Attributes
    ----------
    resolvability : quality.Resolvability | None
        The verdict on the reference cycle from ``quality.assess_resolvability``: whether the peaks are resolvable,
        the mechanism, and the ``model`` it implies. None where it was not asked.
    band_set : fitting.BandSet
        The dataset's band regions, by step.
    shape : fitting.ShapeCalibration
        The peak shape, measured once.
    jobs : list[fitting.FitJob]
        Every half-cycle fitted, with the specification it was fitted with.
    results : list[fitting.FitResult]
        One fit per job, in the same order.
    fitted : bool
        False where the dataset was not decomposed: the reference says it is not resolvable and ``fit_unresolved`` is
        off.
    """

    resolvability: quality.Resolvability | None = None
    band_set: fitting.BandSet = field(default_factory=dict)
    shape: fitting.ShapeCalibration = field(default_factory=fitting.ShapeCalibration)
    jobs: list[fitting.FitJob] = field(default_factory=list)
    results: list[fitting.FitResult] = field(default_factory=list)
    fitted: bool = True


def reference_jobs(
    signals: Mapping[tuple[int, str], HalfCycleSignal],
    detection: Detection,
    profile: Mapping[str, object],
) -> tuple[list[fitting.FitJob], float | None, int | None, int | None]:
    """
    Build the fits of the reference cycle, with the counts the resolvability verdict reads.

    Parameters
    ----------
    signals : Mapping[tuple[int, str], HalfCycleSignal]
        Every half-cycle's signal.
    detection : Detection
        The detected peaks and the reference cycle.
    profile : Mapping[str, object]
        The measured profile classification.

    Returns
    -------
    jobs : list[fitting.FitJob]
        One job per half-cycle of the reference cycle with a curve and peaks.
    shoulder_fraction : float | None
        Shoulders as a fraction of the reference's peaks; None without peaks.
    n_primaries : int | None
        Peaks that are not shoulders; None without peaks.
    n_components : int | None
        Peaks per half-cycle, rounded down; None without peaks.
    """
    jobs: list[fitting.FitJob] = []
    n_shoulders = n_peaks = 0
    for step in ("Charge", "Discharge"):
        key = (detection.reference_cycle, step)
        sig, peaks = signals.get(key), detection.peaks.get(key)
        if sig is None or sig.voltage.size == 0 or peaks is None or peaks.empty:
            continue
        n_peaks += len(peaks)
        if "is_shoulder" in peaks:
            n_shoulders += int(peaks["is_shoulder"].fillna(False).sum())
        jobs.append(
            (sig.voltage, sig.dqdv, fitting.spec_for_profile(peaks, profile), key)
        )
    if not n_peaks:
        return jobs, None, None, None
    return (
        jobs,
        n_shoulders / n_peaks,
        n_peaks - n_shoulders,
        n_peaks // max(len(jobs), 1),
    )


def resolvability(
    dataset: Dataset,
    signals: Mapping[tuple[int, str], HalfCycleSignal],
    detection: Detection,
    profile: Mapping[str, object],
    *,
    verbose: bool = True,
) -> quality.Resolvability:
    """
    Ask of the reference cycle whether there is anything here to decompose, and with what model.

    Parameters
    ----------
    dataset : Dataset
        The dataset; its composition labels the material.
    signals : Mapping[tuple[int, str], HalfCycleSignal]
        Every half-cycle's signal.
    detection : Detection
        The detected peaks and the reference cycle.
    profile : Mapping[str, object]
        The measured profile classification.
    verbose : bool
        Whether to report the verdict.

    Returns
    -------
    quality.Resolvability
        ``quality.assess_resolvability``'s verdict, reconciled across the material (here, this dataset alone).
    """
    jobs, shoulder_fraction, n_primaries, n_components = reference_jobs(
        signals, detection, profile
    )
    name = str(dataset.name)
    verdict_ = quality.assess_resolvability(
        jobs,
        shoulder_fraction=shoulder_fraction,
        n_primaries=n_primaries,
        n_components=n_components,
        verbose=verbose,
    )
    reconciled = quality.reconcile_mechanisms(
        {name: verdict_}, {name: str(dataset.composition or name)}, verbose=verbose
    )
    return reconciled[name]


def fit_jobs(
    signals: Mapping[tuple[int, str], HalfCycleSignal],
    detection: Detection,
    profile: Mapping[str, object],
    model: Mapping[str, Any],
    *,
    fit_limit: int | None = None,
    skip: Collection[tuple[int, str]] = (),
) -> list[fitting.FitJob]:
    """
    Build the fit of every half-cycle there is something to fit in.

    Parameters
    ----------
    signals : Mapping[tuple[int, str], HalfCycleSignal]
        Every half-cycle's signal.
    detection : Detection
        The detected peaks.
    profile : Mapping[str, object]
        The measured profile classification.
    model : Mapping[str, Any]
        The ``model`` of the resolvability verdict: ``band_ceiling_span_fraction`` and ``primaries_only``.
    fit_limit : int | None
        The last cycle to fit; every cycle when None.
    skip : Collection[tuple[int, str]]
        Half-cycles not to fit.

    Returns
    -------
    list[fitting.FitJob]
        One job per half-cycle with a curve and peaks, in key order.
    """
    jobs: list[fitting.FitJob] = []
    for key in sorted(signals):
        sig, peaks = signals[key], detection.peaks.get(key)
        if sig.voltage.size == 0 or peaks is None or peaks.empty:
            continue
        if fit_limit is not None and key[0] > fit_limit:
            continue
        if key in skip:
            continue
        spec = fitting.spec_for_profile(
            peaks,
            profile,
            band_ceiling_span_fraction=model.get("band_ceiling_span_fraction", 0.0),
            primaries_only=bool(model.get("primaries_only", False)),
        )
        jobs.append((sig.voltage, sig.dqdv, spec, key))
    return jobs


def run(
    dataset: Dataset,
    preprocessed: PreprocessResult,
    checked: IntegrityResult,
    detection: Detection,
    *,
    verbose: bool = True,
) -> FittingResult:
    """
    Run the multi-peak fitting stage on one dataset.

    Reproduces the notebook's Cell 9: the resolvability verdict on the reference cycle; the band regions, found from
    every half-cycle up to the fit limit; the peak shape, calibrated on the half-cycles to be fitted with the regions
    seeded; and every fit with that shape held.

    Parameters
    ----------
    dataset : Dataset
        The dataset; ``fit_unresolved`` decides whether an unresolvable dataset is still decomposed.
    preprocessed : PreprocessResult
        The preprocessing stage's result: the profile and every half-cycle's signal.
    checked : IntegrityResult
        The integrity stage's result: the fit limit and the half-cycles that are not measurements.
    detection : Detection
        The detected peaks and the reference cycle.
    verbose : bool
        Whether to report each step.

    Returns
    -------
    FittingResult
        The verdict, the band regions, the shape, the jobs and their fits.
    """
    name = str(dataset.name)
    profile = preprocessed.profile
    signals = preprocessed.signals
    verdict_ = resolvability(dataset, signals, detection, profile, verbose=verbose)
    if (
        verdict_.get("verdict") == quality.RESOLVABILITY_UNRESOLVED
        and not dataset.fit_unresolved
    ):
        logger.warning(
            f"[{name}] : "
            + verdict(
                "caution", "this dataset will NOT be decomposed — fit_unresolved is off"
            )
            + "\n"
            + bullet(
                "Peak positions and the dQ/dV envelope are still reported; the decomposition into per-peak areas is "
                "not, because the reference cycle says the data does not decide it."
            )
        )
        return FittingResult(resolvability=verdict_, fitted=False)
    model = verdict_.get("model") or {}

    if verbose:
        logger.info(f"[{name}] : Step 1 of 3 — where do the peaks fall short?")
    every = fit_jobs(signals, detection, profile, model, fit_limit=checked.fit_limit)
    band_set = fitting.band_regions(every, verbose=False)
    band_set = fitting.reconcile_band_sets(
        {name: band_set}, {name: str(dataset.composition or name)}, verbose=verbose
    )[name]
    if verbose:
        for line in fitting.describe_band_set(band_set):
            logger.info(line)

    jobs = fit_jobs(
        signals,
        detection,
        profile,
        model,
        fit_limit=checked.fit_limit,
        skip=checked.not_measurements,
    )
    if any(band_set.values()):
        jobs = [
            (
                v,
                y,
                sp.replace(
                    band_seeds=[
                        (r["centre"], r["span_mV"]) for r in band_set.get(str(k[1]), [])
                    ]
                ),
                k,
            )
            for (v, y, sp, k) in jobs
        ]
    if verbose:
        logger.info(f"[{name}] : Step 2 of 3 — calibrate the peak shape")
    shape = fitting.calibrate_shape(jobs, verbose=verbose)
    jobs = [
        (
            v,
            y,
            sp.replace(fraction=shape["fraction"], sigma_ratio=shape["sigma_ratio"]),
            k,
        )
        for (v, y, sp, k) in jobs
    ]
    if verbose:
        logger.info(f"[{name}] : Step 3 of 3 — fit every half-cycle")
    results = fitting.fit_many(jobs, verbose=verbose, label="fitting")
    if verbose:
        _log_fits(name, results)
    return FittingResult(
        resolvability=verdict_,
        band_set=band_set,
        shape=shape,
        jobs=jobs,
        results=results,
    )


def _log_fits(name: str, results: list[fitting.FitResult]) -> None:
    """
    Report how many fits returned a result, how many the optimiser was satisfied with, and how many ran out.

    "Converged" has to mean converged: ``success`` is a fit that returned a result, ``converged`` one the optimiser was
    satisfied with. A fit that ran to the evaluation ceiling is reported, and NOT demoted for it: running out while
    still descending is not a failure.

    Parameters
    ----------
    name : str
        The dataset, to label the messages.
    results : list[fitting.FitResult]
        The fits.
    """
    fitted = sum(1 for r in results if r["success"])
    converged = sum(1 for r in results if r["success"] and r.get("converged", True))
    logger.info(
        f"[{name}] : fitted {fitted} of {len(results)}; converged {converged} of {fitted}"
    )
    capped = [r for r in results if r.get("hit_iteration_cap")]
    if capped:
        logger.warning(
            f"[{name}] : "
            + verdict(
                "caution",
                f"{len(capped)} fit(s) ran to the {capped[0].get('max_nfev', 0):,}-evaluation ceiling and stopped",
            )
            + "\n"
            + bullet(
                "Those parameters are where the optimiser ran out of evaluations, not necessarily where it settled. "
                "They are kept and not demoted: what decides whether a component is a measurement is the component."
            )
        )
