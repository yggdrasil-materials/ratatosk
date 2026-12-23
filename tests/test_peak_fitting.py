"""Tests of the multi-peak fitting stage, ``ratatosk.peak_fitting``."""

# pylint: disable=protected-access

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from ratatosk import detect, integrity, peak_fitting, preprocess, quality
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


def _checked(
    fit_limit: int | None = None, skip: set[tuple[int, str]] | None = None
) -> integrity.IntegrityResult:
    """
    Build an integrity result.

    Parameters
    ----------
    fit_limit : int | None
        The last cycle to fit.
    skip : set[tuple[int, str]] | None
        Half-cycles that are not measurements.

    Returns
    -------
    integrity.IntegrityResult
        The result.
    """
    return integrity.IntegrityResult(
        report=pd.DataFrame(),
        band=lambda _c, _s: "clean",
        fit_limit=fit_limit,
        not_measurements=skip or set(),
    )


def test_reference_jobs() -> None:
    """The reference cycle's half-cycles become the calibration jobs; a reference cycle without peaks gives none."""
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
    """Every half-cycle with peaks becomes a fit job, up to the fit limit and leaving out the skipped ones."""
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
    """The verdict on the reference cycle is one of the three, with the model it implies."""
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


def test_run(
    make_dataset: Callable[..., classes.Dataset], caplog: pytest.LogCaptureFixture
) -> None:
    """
    The stage calibrates the shape, then fits every half-cycle it should with it, and logs its progress.

    A half-cycle the integrity stage says to skip is not fitted.
    """
    preprocessed, found = _stages()
    result = peak_fitting.run(
        make_dataset([{"Cycle": 1}]),
        preprocessed,
        _checked(skip={(4, "Charge")}),
        found,
    )
    assert result.fitted
    assert [job[3][0] for job in result.jobs] == [1, 2, 3]
    assert [r["key"] for r in result.results] == [job[3] for job in result.jobs]
    assert all(r["success"] for r in result.results)
    assert [c["centre"] for c in result.results[2]["components"]] == pytest.approx(
        [3.4, 3.806], abs=1e-3
    )
    assert result.shape["n"] == 3
    assert result.jobs[0][2].fraction == result.shape["fraction"]
    assert "Step 3 of 3" in caplog.text
    assert "fitted 3 of 3" in caplog.text


def test_run_not_decomposed(
    make_dataset: Callable[..., classes.Dataset],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unresolvable reference with fit_unresolved off: the verdict and nothing fitted."""
    unresolved = {"verdict": quality.RESOLVABILITY_UNRESOLVED, "model": {}}
    monkeypatch.setattr(
        peak_fitting, "resolvability", lambda *_args, **_kwargs: unresolved
    )
    preprocessed, found = _stages()
    result = peak_fitting.run(
        make_dataset([{"Cycle": 1}], fit_unresolved=False),
        preprocessed,
        _checked(),
        found,
    )
    assert not result.fitted
    assert result.resolvability is unresolved
    assert not result.jobs
    assert "will NOT be decomposed" in caplog.text
    fitted = peak_fitting.run(
        make_dataset([{"Cycle": 1}]),
        preprocessed,
        _checked(fit_limit=2),
        found,
        verbose=False,
    )
    assert fitted.fitted
    assert len(fitted.results) == 2


def test_log_fits(caplog: pytest.LogCaptureFixture) -> None:
    """The log counts the fits that succeeded and converged, and the ones that ran to the evaluation ceiling."""
    results = [
        {"success": True, "converged": True},
        {
            "success": True,
            "converged": False,
            "hit_iteration_cap": True,
            "max_nfev": 20000,
        },
        {"success": False},
    ]
    peak_fitting._log_fits("cell", results)
    text = " ".join(caplog.text.split())
    assert "fitted 2 of 3; converged 1 of 2" in text
    assert "1 fit(s) ran to the 20,000-evaluation ceiling" in text
