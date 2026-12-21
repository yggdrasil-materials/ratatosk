"""Tests of the multi-peak fitting stage, ``ratatosk.peak_fitting``."""

# pylint: disable=protected-access

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ratatosk import detect, peak_fitting, preprocess, quality
from ratatosk.signal import DqDvProfile, HalfCycleSignal

if TYPE_CHECKING:
    from collections.abc import Callable

    from ratatosk import classes

GRID = np.linspace(3.0, 4.2, 241)
PROFILE: DqDvProfile = {
    "class": "broad",
    "iqr_fraction": 0.5,
    "plateau_fraction": 0.1,
    "description": "broad",
}


def _curve(cycle: int) -> np.ndarray:
    """
    Two peaks, the second drifting 2 mV a cycle.

    Parameters
    ----------
    cycle : int
        The cycle.

    Returns
    -------
    np.ndarray
        dQ/dV on ``GRID``.
    """
    return 50.0 * np.exp(-0.5 * ((GRID - 3.4) / 0.03) ** 2) + 30.0 * np.exp(
        -0.5 * ((GRID - 3.8 - 0.002 * cycle) / 0.03) ** 2
    )


def _stages(n_cycles: int = 4) -> tuple[preprocess.PreprocessResult, detect.Detection]:
    """
    Build the preprocessing and detection results for a run of charge half-cycles, the last with no curve.

    Parameters
    ----------
    n_cycles : int
        Cycles with a curve.

    Returns
    -------
    tuple[preprocess.PreprocessResult, detect.Detection]
        The two results.
    """
    signals = {
        (c, "Charge"): HalfCycleSignal(
            cycle=c, step="Charge", direction=1.0, voltage=GRID, dqdv=_curve(c)
        )
        for c in range(1, n_cycles + 1)
    }
    signals[(n_cycles + 1, "Charge")] = HalfCycleSignal(
        cycle=n_cycles + 1, step="Charge", direction=1.0
    )
    preprocessed = preprocess.PreprocessResult(
        profile=PROFILE,
        params={},
        overrides_ignored={},
        window=(3.0, 4.2),
        signals=signals,
    )
    found = detect.detect_all(signals, reference_cycle=2, verbose=False)
    return preprocessed, found


def test_reference_jobs() -> None:
    preprocessed, found = _stages()
    jobs, shoulder_fraction, n_primaries, n_components = peak_fitting.reference_jobs(
        preprocessed.signals, found, PROFILE
    )
    assert [job[3] for job in jobs] == [(2, "Charge")]
    assert (shoulder_fraction, n_primaries, n_components) == (0.0, 2, 2)
    found.reference_cycle = 9
    assert peak_fitting.reference_jobs(preprocessed.signals, found, PROFILE) == (
        [],
        None,
        None,
        None,
    )


def test_fit_jobs() -> None:
    preprocessed, found = _stages()
    model = {"band_ceiling_span_fraction": 0.3, "primaries_only": True}
    jobs = peak_fitting.fit_jobs(preprocessed.signals, found, PROFILE, model)
    assert [job[3][0] for job in jobs] == [1, 2, 3, 4]
    assert jobs[0][2].band_ceiling == 0.3
    limited = peak_fitting.fit_jobs(
        preprocessed.signals, found, PROFILE, {}, fit_limit=2, skip={(1, "Charge")}
    )
    assert [job[3] for job in limited] == [(2, "Charge")]
    assert limited[0][2].band_ceiling == 0.0


def test_resolvability(make_dataset: Callable[..., classes.Dataset]) -> None:
    preprocessed, found = _stages()
    verdict = peak_fitting.resolvability(
        make_dataset([{"Cycle": 1}]), preprocessed.signals, found, PROFILE
    )
    assert verdict["verdict"] in {
        quality.RESOLVABILITY_RESOLVED,
        quality.RESOLVABILITY_QUALIFIED,
        quality.RESOLVABILITY_UNRESOLVED,
    }
    assert "model" in verdict
